"""Native OI/funding candidate tournament with an immutable locked holdout.

The adapter reads native ancillary observations directly.  In particular, it
never expands funding cadence: catalogued unavailable funding intervals are
excluded from every selection and evaluation window.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping

import duckdb
import numpy as np

from .oi_strategy import OI_FUNDING_DELTA_GRID, OIFundingDeltaGrid, UNAVAILABLE_UM_FUNDING_INTERVALS
from .walkforward import WalkForwardConfig, generate_walk_forward_splits

_BPS_PER_RETURN = 10_000.0
_LOCKED_HOLDOUT_START_MS = int(datetime(2026, 7, 10, tzinfo=timezone.utc).timestamp() * 1_000)
_LOCKED_HOLDOUT_END_MS_EXCLUSIVE = int(datetime(2026, 8, 9, tzinfo=timezone.utc).timestamp() * 1_000)


@dataclass(frozen=True, slots=True)
class OITournamentConfig:
    """Predeclared OI tournament settings.

    The entry and markout prices are volume-weighted prices of completed
    footprint bars.  This is deliberately a bar proxy, not an invented quote.
    Costs are fixed and two-sided.  No return, tail, or activity gate is
    applied: this adapter records the holdout outcome rather than promoting a
    backtest threshold to a discovery rule.
    """

    bar_definition_id: str | None = None
    markout_horizon_ms: int = 5 * 60 * 1_000
    min_train_decisions: int = 2_000
    test_decisions: int = 500
    min_folds: int = 2
    half_spread_bps: float = 0.5
    fee_bps: float = 0.5
    grid: OIFundingDeltaGrid = OI_FUNDING_DELTA_GRID

    def __post_init__(self) -> None:
        if self.bar_definition_id is not None and (not isinstance(self.bar_definition_id, str) or not self.bar_definition_id.strip()):
            raise ValueError("bar_definition_id must be a non-empty string or None")
        for name in ("markout_horizon_ms", "min_train_decisions", "test_decisions", "min_folds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("half_spread_bps", "fee_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")
            object.__setattr__(self, name, float(value))
        if not isinstance(self.grid, OIFundingDeltaGrid):
            raise TypeError("grid must be an OIFundingDeltaGrid")

    @property
    def round_trip_cost_bps(self) -> float:
        return 2.0 * (self.half_spread_bps + self.fee_bps)


@dataclass(frozen=True, slots=True)
class OITournamentResult:
    run_id: str
    artifact_path: Path
    ranked_artifact_path: Path
    rejected_artifact_path: Path | None
    verdict: str
    reasons: tuple[str, ...]
    selected_candidate_ids: tuple[str, ...]
    accepted_candidate_id: str | None

    def __post_init__(self) -> None:
        if len(self.run_id) != 64 or any(char not in "0123456789abcdef" for char in self.run_id):
            raise ValueError("run_id must be a SHA-256 hex digest")
        if self.verdict not in {"accepted", "rejected"}:
            raise ValueError("verdict must be accepted or rejected")
        if (self.verdict == "accepted") != (self.accepted_candidate_id is not None):
            raise ValueError("accepted candidate must agree with verdict")


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _columns(connection: duckdb.DuckDBPyConnection, table: str, required: set[str]) -> None:
    try:
        present = {str(row[1]) for row in connection.execute(f"PRAGMA table_info('{table}')").fetchall()}
    except duckdb.Error as error:
        raise ValueError(f"{table} is unavailable") from error
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"{table} lacks required columns: {', '.join(missing)}")


def _manifest(connection: duckdb.DuckDBPyConnection, source_run_id: str) -> tuple[str, str, str]:
    row = connection.execute("SELECT market_type, symbol, source_manifest_json FROM footprint_runs WHERE source_run_id = ?", [source_run_id]).fetchone()
    if row is None:
        raise ValueError("source_run_id has no persisted footprint run")
    market, symbol, manifest = (str(value) for value in row)
    if market != "um" or symbol != "BTCUSDT":
        raise ValueError("OI tournament accepts only the BTCUSDT UM source run")
    try:
        json.loads(manifest)
    except json.JSONDecodeError as error:
        raise ValueError("source run has invalid source-manifest lineage") from error
    return market, symbol, manifest


def _definition(connection: duckdb.DuckDBPyConnection, source_run_id: str, requested: str | None) -> str:
    rows = connection.execute(
        "SELECT bar_definition_id FROM footprint_bar_definitions WHERE source_run_id = ? ORDER BY bar_definition_id", [source_run_id]
    ).fetchall()
    available = tuple(str(row[0]) for row in rows)
    if not available:
        raise ValueError("source run has no footprint bar definitions")
    if requested is not None:
        if requested not in available:
            raise ValueError("bar_definition_id is not available on the source run")
        return requested
    time_definitions = tuple(item for item in available if item.startswith("time-"))
    if len(time_definitions) == 1:
        return time_definitions[0]
    if len(available) == 1:
        return available[0]
    raise ValueError("bar_definition_id is required when the source has multiple time-bar definitions")


def _coverage_exclusions(connection: duckdb.DuckDBPyConnection) -> tuple[tuple[int, int, str], ...]:
    _columns(connection, "ancillary_catalog_coverage", {"source_family", "start_time_ms", "end_time_ms", "availability"})
    rows = connection.execute(
        """SELECT start_time_ms, end_time_ms, coalesce(unavailable_reason, 'unavailable')
           FROM ancillary_catalog_coverage
           WHERE source_family = 'fundingRate' AND availability <> 'available'
           ORDER BY start_time_ms, end_time_ms"""
    ).fetchall()
    catalogued = {(int(start), int(end)): str(reason) for start, end, reason in rows}
    # The catalog is the primary provenance for a gap.  The strategy declaration
    # makes August exclusion non-optional for a reduced fixture without that row.
    for start, end in UNAVAILABLE_UM_FUNDING_INTERVALS:
        catalogued.setdefault((start, end), "declared_unavailable_funding_interval")
    return tuple((start, end, reason) for (start, end), reason in sorted(catalogued.items()))


def _events(
    footprint: duckdb.DuckDBPyConnection,
    ancillary: duckdb.DuckDBPyConnection,
    source_run_id: str,
    bar_definition_id: str,
    parameters: object,
    config: OITournamentConfig,
    exclusions: tuple[tuple[int, int, str], ...],
) -> list[tuple[int, int, float]]:
    """Return decision time, markout completion time, and signed pre-cost return.

    SQL retains the complete raw footprint relation in DuckDB.  The direction
    stack is recomputed from base quantities for the requested ratio/length;
    stored source-run imbalance flags are intentionally not reused for a grid
    point with different thresholds.
    """
    parameter = parameters
    excluded_sql = " AND ".join("oi.event_time_ms NOT BETWEEN ? AND ?" for _ in exclusions)
    # Half-open intervals are rendered as explicit comparisons because BETWEEN
    # would incorrectly include the first valid millisecond after a gap.
    excluded_sql = " AND ".join("NOT (oi.event_time_ms >= ? AND oi.event_time_ms < ?)" for _ in exclusions) or "TRUE"
    query = f"""
        WITH oi_rows AS (
            SELECT event_time_ms, open_interest_base_qty,
                   lag(open_interest_base_qty) OVER (ORDER BY event_time_ms) AS prior_oi
            FROM ancillary.ancillary_open_interest_funding
            WHERE market_type = 'um' AND symbol = 'BTCUSDT' AND open_interest_base_qty IS NOT NULL
        ), base AS (
            SELECT oi.event_time_ms, oi.open_interest_base_qty / oi.prior_oi - 1.0 AS oi_change,
                   funding.funding_rate, bars.bar_sequence, bars.bar_end_time_ms
            FROM oi_rows AS oi
            JOIN LATERAL (
                SELECT funding_rate, event_time_ms FROM ancillary.ancillary_open_interest_funding
                WHERE market_type = 'um' AND symbol = 'BTCUSDT' AND funding_rate IS NOT NULL
                  AND event_time_ms <= oi.event_time_ms
                ORDER BY event_time_ms DESC LIMIT 1
            ) AS funding ON TRUE
            JOIN LATERAL (
                SELECT bar_sequence, bar_end_time_ms FROM footprint_bars
                WHERE source_run_id = ? AND symbol = 'BTCUSDT' AND bar_definition_id = ?
                  AND bar_end_time_ms <= oi.event_time_ms
                ORDER BY bar_end_time_ms DESC LIMIT 1
            ) AS bars ON TRUE
            WHERE oi.prior_oi > 0.0
              AND oi.event_time_ms - funding.event_time_ms <= ?
              AND oi.event_time_ms - bars.bar_end_time_ms <= ?
              AND {excluded_sql}
        ), level_sides AS (
            SELECT base.event_time_ms, base.oi_change, base.funding_rate, base.bar_sequence,
                   cells.price_tick, cells.price,
                   CASE WHEN cells.buy_base_volume > cells.sell_base_volume
                                  AND (cells.sell_base_volume = 0.0 OR cells.buy_base_volume / cells.sell_base_volume >= ?)
                        THEN 1
                        WHEN cells.sell_base_volume > cells.buy_base_volume
                                  AND (cells.buy_base_volume = 0.0 OR cells.sell_base_volume / cells.buy_base_volume >= ?)
                        THEN -1 END AS imbalance_side,
                   cells.buy_base_volume, cells.sell_base_volume
            FROM base JOIN footprint_cells AS cells
              ON cells.source_run_id = ? AND cells.symbol = 'BTCUSDT' AND cells.bar_definition_id = ?
             AND cells.bar_sequence = base.bar_sequence
        ), grouped AS (
            SELECT *, row_number() OVER (PARTITION BY event_time_ms ORDER BY price_tick)
                       - row_number() OVER (PARTITION BY event_time_ms, imbalance_side ORDER BY price_tick) AS stack_group
            FROM level_sides
        ), stack_sizes AS (
            SELECT *, count(*) OVER (PARTITION BY event_time_ms, imbalance_side, stack_group) AS stack_size,
                   sum(price * (buy_base_volume + sell_base_volume)) OVER (PARTITION BY event_time_ms)
                     / nullif(sum(buy_base_volume + sell_base_volume) OVER (PARTITION BY event_time_ms), 0.0) AS entry_price,
                   sum(buy_base_volume - sell_base_volume) OVER (PARTITION BY event_time_ms)
                     / nullif(sum(buy_base_volume + sell_base_volume) OVER (PARTITION BY event_time_ms), 0.0) AS delta_fraction
            FROM grouped
        ), signals AS (
            SELECT DISTINCT event_time_ms,
                   CASE WHEN oi_change >= ? AND delta_fraction >= ? AND funding_rate >= ?
                                  AND imbalance_side = 1 AND stack_size >= ? THEN -1
                        WHEN oi_change >= ? AND delta_fraction <= -? AND funding_rate <= -?
                                  AND imbalance_side = -1 AND stack_size >= ? THEN 1 END AS side,
                   entry_price
            FROM stack_sizes
        ), realized AS (
            SELECT signals.event_time_ms, signals.side, signals.entry_price,
                   candidate.markout_time_ms, markout.markout_price
            FROM signals
            JOIN LATERAL (
                SELECT bar_sequence, bar_end_time_ms AS markout_time_ms
                FROM footprint_bars
                WHERE source_run_id = ? AND symbol = 'BTCUSDT' AND bar_definition_id = ?
                  AND bar_end_time_ms >= signals.event_time_ms + ?
                ORDER BY bar_end_time_ms LIMIT 1
            ) AS candidate ON signals.side IS NOT NULL
            JOIN LATERAL (
                SELECT sum(c.price * (c.buy_base_volume + c.sell_base_volume))
                         / nullif(sum(c.buy_base_volume + c.sell_base_volume), 0.0) AS markout_price
                FROM footprint_cells AS c
                WHERE c.source_run_id = ? AND c.symbol = 'BTCUSDT' AND c.bar_definition_id = ?
                  AND c.bar_sequence = candidate.bar_sequence
            ) AS markout ON TRUE
            WHERE signals.side IS NOT NULL AND signals.entry_price > 0.0 AND markout.markout_price > 0.0
        )
        SELECT event_time_ms, markout_time_ms, side * (markout_price / entry_price - 1.0) AS gross_return
        FROM realized ORDER BY event_time_ms, markout_time_ms
    """
    exclusion_values: list[object] = []
    for start, end, _ in exclusions:
        exclusion_values.extend((start, end))
    values: list[object] = [
        source_run_id, bar_definition_id, parameter.max_funding_age_ms, parameter.max_bar_age_ms,
        *exclusion_values,
        parameter.imbalance_ratio, parameter.imbalance_ratio, source_run_id, bar_definition_id,
        parameter.minimum_oi_change_fraction, parameter.minimum_delta_fraction, parameter.minimum_funding_rate, parameter.minimum_stack_length,
        parameter.minimum_oi_change_fraction, parameter.minimum_delta_fraction, parameter.minimum_funding_rate, parameter.minimum_stack_length,
        source_run_id, bar_definition_id, config.markout_horizon_ms, source_run_id, bar_definition_id,
    ]
    try:
        return [(int(time), int(markout_time), float(ret)) for time, markout_time, ret in footprint.execute(query, values).fetchall()]
    except duckdb.Error as error:
        raise ValueError("native OI/funding candidate events cannot be evaluated") from error


def _metrics(
    events: list[tuple[int, int, float]],
    start: int,
    end: int,
    realized_by: int,
    cost: float,
) -> dict[str, object] | None:
    values = np.asarray([
        value for decision_time, markout_time, value in events
        if start <= decision_time < end and markout_time <= realized_by
    ], dtype=float)
    if not values.size:
        return None
    net = values - cost
    return {
        "observations": int(values.size), "active_observations": int(values.size), "active_rate": 1.0,
        "gross_return": {"sum": float(values.sum()), "mean": float(values.mean())},
        "net_return": {"sum": float(net.sum()), "mean": float(net.mean())},
        "cost": {"sum": float(cost * values.size), "mean": float(cost)},
        "tail": {"net_q01": float(np.quantile(net, .01)), "net_q05": float(np.quantile(net, .05))},
    }


def _zero_baseline(observations: int) -> dict[str, object]:
    return {
        "observations": observations, "active_observations": 0, "active_rate": 0.0,
        "gross_return": {"sum": 0.0, "mean": 0.0},
        "net_return": {"sum": 0.0, "mean": 0.0},
        "cost": {"sum": 0.0, "mean": 0.0},
        "tail": {"net_q01": 0.0, "net_q05": 0.0},
    }

def _rank(item: Mapping[str, object]) -> tuple[float, float, int, str]:
    metrics = item["train_metrics"]  # type: ignore[index]
    return (-float(metrics["net_return"]["mean"]), -float(metrics["tail"]["net_q05"]), -int(metrics["observations"]), str(item["candidate_id"]))  # type: ignore[index]


def run_oi_tournament(
    footprint_duckdb_path: str | Path,
    ancillary_duckdb_path: str | Path,
    source_run_id: str,
    *,
    output_directory: str | Path,
    config: OITournamentConfig = OITournamentConfig(),
) -> OITournamentResult:
    """Run static OI/funding candidates through train-only OOS and locked holdout.

    August funding is excluded from all outputs, including the otherwise fixed
    Jul 10--Aug 08 locked window.  Thus the holdout evidence carries explicit
    coverage metadata instead of silently using stale July funding.
    """
    if not isinstance(config, OITournamentConfig):
        raise TypeError("config must be an OITournamentConfig")
    if not isinstance(source_run_id, str) or not source_run_id.strip():
        raise ValueError("source_run_id must be a non-empty string")
    footprint_path, ancillary_path = Path(footprint_duckdb_path).resolve(), Path(ancillary_duckdb_path).resolve()
    try:
        footprint = duckdb.connect(str(footprint_path), read_only=True)
        ancillary = duckdb.connect(str(ancillary_path), read_only=True)
    except duckdb.Error as error:
        raise ValueError("DuckDB paths must reference readable databases") from error
    try:
        _columns(footprint, "footprint_bars", {"source_run_id", "bar_definition_id", "bar_sequence", "bar_end_time_ms"})
        _columns(footprint, "footprint_cells", {"source_run_id", "bar_definition_id", "bar_sequence", "price_tick", "price", "buy_base_volume", "sell_base_volume"})
        _columns(ancillary, "ancillary_open_interest_funding", {"event_time_ms", "open_interest_base_qty", "funding_rate", "market_type", "symbol"})
        market, symbol, manifest = _manifest(footprint, source_run_id)
        definition = _definition(footprint, source_run_id, config.bar_definition_id)
        exclusions = _coverage_exclusions(ancillary)
        # Attach lets all joins execute in the footprint connection without any
        # row transfer through Python.
        escaped = str(ancillary_path).replace("'", "''")
        footprint.execute(f"ATTACH '{escaped}' AS ancillary (READ_ONLY)")
        parameters = config.grid.parameters()
        candidate_events = {parameter.signal_id: _events(footprint, ancillary, source_run_id, definition, parameter, config, exclusions) for parameter in parameters}
    finally:
        ancillary.close()
        footprint.close()

    decision_times = np.asarray(sorted({time for rows in candidate_events.values() for time, _, _ in rows if time < _LOCKED_HOLDOUT_START_MS}), dtype=np.int64)
    try:
        splits = generate_walk_forward_splits(decision_times, WalkForwardConfig(mode="expanding", min_train_samples=config.min_train_decisions, test_samples=config.test_decisions, embargo_samples=0, lookahead_samples=1), market_id=f"{market}:{symbol}")
        split_error: str | None = None
    except ValueError as error:
        splits, split_error = (), str(error)
    cost = config.round_trip_cost_bps / _BPS_PER_RETURN
    folds: list[dict[str, object]] = []
    selected_ids: list[str] = []
    fold_failures: list[str] = []
    for split in splits:
        train_start = int(decision_times[split.train_indices[0]])
        train_stop = int(split.train_indices[-1]) + 1
        train_end = int(decision_times[train_stop])
        test_start = int(decision_times[split.test_indices[0]])
        test_stop = int(split.test_indices[-1]) + 1
        test_end = int(decision_times[test_stop]) if test_stop < decision_times.size else int(decision_times[-1]) + 1
        ranked = [{"candidate_id": candidate_id, "train_metrics": metrics} for candidate_id, rows in candidate_events.items() if (metrics := _metrics(rows, train_start, train_end, test_start, cost)) is not None]
        if not ranked:
            fold_failures.append(f"fold {split.fold} has no realized train events")
            continue
        selected = min(ranked, key=_rank)
        oos = _metrics(candidate_events[str(selected["candidate_id"])], test_start, test_end, test_end, cost)
        if oos is None:
            fold_failures.append(f"fold {split.fold} selected candidate has no realized OOS events")
            continue
        folds.append({"fold": split.fold, "train_window": {"start_time_ms": train_start, "end_time_ms_exclusive": train_end}, "test_window": {"start_time_ms": test_start, "end_time_ms_exclusive": test_end}, "selection": {"scope": "train_only", **selected}, "out_of_sample": {"signal_metrics": oos, "baseline_metrics": _zero_baseline(int(oos["observations"]))}})
        selected_ids.append(str(selected["candidate_id"]))

    final_ranked = [{"candidate_id": candidate_id, "train_metrics": metrics} for candidate_id, rows in candidate_events.items() if (metrics := _metrics(rows, 1, _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_START_MS, cost)) is not None]
    final_ranked.sort(key=_rank)
    for rank, row in enumerate(final_ranked, 1):
        row["rank"] = rank
    reasons: list[str] = []
    if split_error is not None:
        reasons.append(f"inadequate chronological OOS folds: {split_error}")
    elif len(splits) < config.min_folds:
        reasons.append(f"inadequate chronological OOS folds: found {len(splits)}, require {config.min_folds}")
    reasons.extend(fold_failures)
    selection: dict[str, object] | None = None
    evaluation: dict[str, object] | None = None
    if not final_ranked:
        reasons.append("no candidate has realized pre-holdout train events")
    else:
        selected = final_ranked[0]
        selected_id = str(selected["candidate_id"])
        selection = {"scope": "train_only", "candidate_id": selected_id, "train_metrics": selected["train_metrics"]}
        holdout = _metrics(candidate_events[selected_id], _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE, cost)
        if holdout is None:
            reasons.append("train-selected candidate has no realized covered locked-holdout events")
        else:
            evaluation = {"signal_metrics": holdout, "baseline_metrics": _zero_baseline(int(holdout["observations"]))}
    verdict = "accepted" if not reasons and final_ranked else "rejected"
    accepted_id = str(final_ranked[0]["candidate_id"]) if verdict == "accepted" else None
    identity = {"kind": "oi_funding_candidate_tournament", "footprint_duckdb_path": str(footprint_path), "ancillary_duckdb_path": str(ancillary_path), "source_run_id": source_run_id, "source_manifest_sha256": sha256(manifest.encode()).hexdigest(), "configuration": asdict(config), "realization_boundary": "markout_completion_v1", "coverage_exclusions": exclusions}
    run_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()).hexdigest()
    coverage = [{"start_time_ms": start, "end_time_ms_exclusive": end, "reason": reason} for start, end, reason in exclusions]
    common: dict[str, object] = {"run_id": run_id, "kind": "oi_funding_candidate_tournament", "protocol": "expanding_train_only_oos_then_locked_holdout", "market": {"market_type": market, "symbol": symbol}, "source_run": {"id": source_run_id, "footprint_duckdb_path": str(footprint_path), "ancillary_duckdb_path": str(ancillary_path), "source_manifest_sha256": sha256(manifest.encode()).hexdigest(), "bar_definition_id": definition}, "configuration": asdict(config), "realization_boundary": "markout_completion_v1", "cost_assumptions": {"half_spread_bps": config.half_spread_bps, "fee_bps": config.fee_bps, "round_trip_cost_bps": config.round_trip_cost_bps}, "coverage_exclusions": coverage, "gates": {"status": "skipped", "reason": "protocol records outcomes without return, tail, or activity acceptance gates"}, "folds": folds, "selected_candidate_ids": selected_ids, "ranked_candidates": final_ranked}
    output = Path(output_directory)
    ranked_path = output / f"{run_id}.ranked.json"
    _persist(ranked_path, common)
    artifact = {**common, "verdict": verdict, "reasons": reasons, "accepted_candidate_id": accepted_id, "locked_holdout": {"start_time_ms": _LOCKED_HOLDOUT_START_MS, "end_time_ms_exclusive": _LOCKED_HOLDOUT_END_MS_EXCLUSIVE, "selection": selection, "evaluation": evaluation}}
    artifact_path = output / f"{run_id}.json"
    _persist(artifact_path, artifact)
    rejected_path: Path | None = None
    if verdict == "rejected":
        rejected_path = output / f"{run_id}.rejected.json"
        _persist(rejected_path, artifact)
    return OITournamentResult(run_id, artifact_path, ranked_path, rejected_path, verdict, tuple(reasons), tuple(selected_ids), accepted_id)


__all__ = ["OITournamentConfig", "OITournamentResult", "run_oi_tournament"]
