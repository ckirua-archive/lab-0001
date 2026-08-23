"""Causal prior-session profile tournament over one immutable UM footprint run.

The fixed grid is declared in :mod:`profile_strategy`; this runner neither
constructs partial current-session profiles nor selects a grid point from OOS
or locked-holdout returns.  It materializes the source-run events before
selection and requires each partition's markout to have completed by that
partition boundary.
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

from .profile import raw_profile
from .profile_strategy import PROFILE_MEAN_REVERSION_GRID, ProfileMeanReversionParameters
from .sessions import SessionAssignment, SessionId, iter_session_boundaries
from .walkforward import WalkForwardConfig, generate_walk_forward_splits

_BPS_PER_RETURN = 10_000.0
_DEFAULT_BAR_DEFINITION_ID = "time-60000ms"
_DEFAULT_MARKOUT_HORIZON_MS = 5 * 60_000
_LOCKED_HOLDOUT_START_MS = int(datetime(2026, 7, 10, tzinfo=timezone.utc).timestamp() * 1_000)
_LOCKED_HOLDOUT_END_MS_EXCLUSIVE = int(datetime(2026, 8, 9, tzinfo=timezone.utc).timestamp() * 1_000)
_EVENT_COLUMNS = ("source_run_id", "candidate_id", "decision_time_ms", "entry_time_ms", "markout_time_ms", "side", "entry_price", "markout_price")


@dataclass(frozen=True, slots=True)
class ProfileTournamentConfig:
    """Predeclared causal profile protocol and fixed two-sided execution cost."""
    bar_definition_id: str = _DEFAULT_BAR_DEFINITION_ID
    markout_horizon_ms: int = _DEFAULT_MARKOUT_HORIZON_MS
    min_train_decisions: int = 10_000
    test_decisions: int = 2_000
    min_folds: int = 2
    half_spread_bps: float = 0.5
    fee_bps: float = 0.5
    min_holdout_active_events: int = 1
    minimum_holdout_net_return: float = 0.0
    minimum_holdout_tail_return: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.bar_definition_id, str) or not self.bar_definition_id:
            raise ValueError("bar_definition_id must be non-empty")
        for name in ("markout_horizon_ms", "min_train_decisions", "test_decisions", "min_folds", "min_holdout_active_events"):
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
        return 2.0 * (self.half_spread_bps + self.fee_bps)


@dataclass(frozen=True, slots=True)
class ProfileTournamentResult:
    run_id: str
    artifact_path: Path
    ranked_artifact_path: Path
    rejected_artifact_path: Path | None
    verdict: str
    reasons: tuple[str, ...]
    selected_candidate_ids: tuple[str, ...]
    accepted_candidate_id: str | None


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    temporary.replace(path)


def _columns(connection: duckdb.DuckDBPyConnection, table: str, required: set[str]) -> None:
    try:
        present = {str(row[1]) for row in connection.execute("SELECT * FROM pragma_table_info(?)", [table]).fetchall()}
    except duckdb.Error as error:
        raise ValueError(f"required relation is unavailable: {table}") from error
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"{table} lacks required columns: {', '.join(missing)}")


def _source_run(connection: duckdb.DuckDBPyConnection, source_run_id: str, definition: str) -> tuple[str, str, str]:
    _columns(connection, "footprint_runs", {"source_run_id", "market_type", "symbol", "source_manifest_json"})
    _columns(connection, "footprint_bars", {"source_run_id", "symbol", "bar_definition_id", "bar_sequence", "bar_start_time_ms", "bar_end_time_ms"})
    _columns(connection, "footprint_cells", {"source_run_id", "symbol", "bar_definition_id", "bar_sequence", "price", "buy_base_volume", "sell_base_volume"})
    row = connection.execute("SELECT market_type, symbol, source_manifest_json FROM footprint_runs WHERE source_run_id = ?", [source_run_id]).fetchone()
    if row is None:
        raise ValueError("source_run_id has no persisted footprint run")
    market, symbol, manifest = map(str, row)
    if (market, symbol) != ("um", "BTCUSDT"):
        raise ValueError("profile tournament accepts only the BTCUSDT UM source run")
    try:
        json.loads(manifest)
    except json.JSONDecodeError as error:
        raise ValueError("source run has invalid source-manifest lineage") from error
    count = connection.execute("SELECT count(*) FROM footprint_bars WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?", [source_run_id, symbol, definition]).fetchone()
    if count is None or int(count[0]) == 0:
        raise ValueError("source run has no bars for bar_definition_id")
    return market, symbol, manifest


def _candidate_id(parameters: ProfileMeanReversionParameters) -> str:
    return (f"profile-mean-reversion:session={parameters.session_id.value}:delta={parameters.minimum_delta_fraction:g}"
            f":extension-bps={parameters.minimum_extension_bps:g}:value-area={parameters.value_area_fraction:g}")


def _profiles(connection: duckdb.DuckDBPyConnection, source_run_id: str, symbol: str, definition: str) -> tuple[dict[tuple[SessionId, int], tuple[float, float, float]], dict[SessionId, tuple[SessionAssignment, ...]]]:
    bounds = connection.execute("SELECT min(bar_start_time_ms), max(bar_end_time_ms) FROM footprint_bars WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?", [source_run_id, symbol, definition]).fetchone()
    assert bounds is not None
    start, end = int(bounds[0]), int(bounds[1]) + 1
    assignments = {session: tuple(iter_session_boundaries(session, start, end)) for session in (SessionId.ASIA, SessionId.LONDON, SessionId.NEW_YORK)}
    requested = [(item.session_id.value, item.start_time_ms, item.end_time_ms) for values in assignments.values() for item in values]
    values_sql = ", ".join("(?, ?, ?)" for _ in requested)
    parameters: list[object] = [value for item in requested for value in item] + [source_run_id, symbol, definition]
    rows = connection.execute(f"""WITH requested(session_id, start_time_ms, end_time_ms) AS (VALUES {values_sql})
        SELECT requested.session_id, requested.start_time_ms, cells.price,
               sum(cast(cells.buy_base_volume + cells.sell_base_volume AS DOUBLE)) AS volume
        FROM requested JOIN footprint_bars AS bars
          ON bars.bar_start_time_ms >= requested.start_time_ms AND bars.bar_end_time_ms <= requested.end_time_ms
        JOIN footprint_cells AS cells ON cells.source_run_id = bars.source_run_id AND cells.symbol = bars.symbol
          AND cells.bar_definition_id = bars.bar_definition_id AND cells.bar_sequence = bars.bar_sequence
        WHERE bars.source_run_id = ? AND bars.symbol = ? AND bars.bar_definition_id = ?
        GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""", parameters).fetchall()
    grouped: dict[tuple[SessionId, int], tuple[list[float], list[float]]] = {}
    for session, begin, price, volume in rows:
        key = (SessionId(str(session)), int(begin))
        pair = grouped.setdefault(key, ([], []))
        pair[0].append(float(price)); pair[1].append(float(volume))
    output: dict[tuple[SessionId, int], tuple[float, float, float]] = {}
    for key, (prices, volumes) in grouped.items():
        levels = raw_profile(prices, volumes)
        output[key] = (levels.poc_price, levels.value_area_low_price, levels.value_area_high_price)
    return output, assignments


def _materialize(connection: duckdb.DuckDBPyConnection, source_run_id: str, symbol: str, config: ProfileTournamentConfig) -> int:
    """Replace this run's profile rows using completed prior-session profiles only.

    Bars expose no last-trade close in the footprint store; their source-auditable
    volume-weighted cell price is used for both the closed-bar decision price and
    later markout price.  The SQL query returns only minute-bar aggregates, while
    per-session profile levels were built from every enclosed footprint cell.
    """
    profile_levels, assignments = _profiles(connection, source_run_id, symbol, config.bar_definition_id)
    bar_rows = connection.execute("""SELECT bars.bar_start_time_ms, bars.bar_end_time_ms,
              sum(cast(cells.price * (cells.buy_base_volume + cells.sell_base_volume) AS DOUBLE))
                / nullif(sum(cast(cells.buy_base_volume + cells.sell_base_volume AS DOUBLE)), 0.0) AS price,
              sum(cast(cells.buy_base_volume AS DOUBLE)) AS buy, sum(cast(cells.sell_base_volume AS DOUBLE)) AS sell
        FROM footprint_bars AS bars JOIN footprint_cells AS cells
          ON cells.source_run_id = bars.source_run_id AND cells.symbol = bars.symbol
         AND cells.bar_definition_id = bars.bar_definition_id AND cells.bar_sequence = bars.bar_sequence
        WHERE bars.source_run_id = ? AND bars.symbol = ? AND bars.bar_definition_id = ?
        GROUP BY bars.bar_sequence, bars.bar_start_time_ms, bars.bar_end_time_ms ORDER BY bars.bar_start_time_ms""", [source_run_id, symbol, config.bar_definition_id]).fetchall()
    bars = [(int(start), int(end), float(price), float(buy), float(sell)) for start, end, price, buy, sell in bar_rows if price is not None and float(price) > 0.0]
    markout_index = 0
    rows: list[tuple[object, ...]] = []
    assignment_index = {session: 0 for session in assignments}
    for start, end, price, buy, sell in bars:
        while markout_index < len(bars) and bars[markout_index][1] < end + config.markout_horizon_ms:
            markout_index += 1
        if markout_index >= len(bars):
            break
        markout_time, markout_price = bars[markout_index][1], bars[markout_index][2]
        total = buy + sell
        if total <= 0.0:
            continue
        delta_fraction = (buy - sell) / total
        for session, occurrences in assignments.items():
            index = assignment_index[session]
            while index < len(occurrences) and occurrences[index].end_time_ms <= start:
                index += 1
            assignment_index[session] = index
            if index == 0 or index >= len(occurrences):
                continue
            current = occurrences[index]
            if not (current.start_time_ms <= start and end <= current.end_time_ms):
                continue
            prior = profile_levels.get((session, occurrences[index - 1].start_time_ms))
            if prior is None:
                continue
            poc, val, vah = prior
            for parameters in (item for item in PROFILE_MEAN_REVERSION_GRID if item.session_id is session):
                extension = parameters.minimum_extension_bps / _BPS_PER_RETURN
                side: float | None = None
                if price >= vah * (1.0 + extension) and delta_fraction >= parameters.minimum_delta_fraction:
                    side = -1.0
                elif price <= val * (1.0 - extension) and delta_fraction <= -parameters.minimum_delta_fraction:
                    side = 1.0
                if side is not None:
                    rows.append((source_run_id, _candidate_id(parameters), end, end, markout_time, side, price, markout_price))
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute("""CREATE TABLE IF NOT EXISTS footprint_candidate_events (
            source_run_id VARCHAR NOT NULL, candidate_id VARCHAR NOT NULL, decision_time_ms BIGINT NOT NULL,
            entry_time_ms BIGINT NOT NULL, markout_time_ms BIGINT NOT NULL, side DOUBLE NOT NULL,
            entry_price DOUBLE NOT NULL, markout_price DOUBLE NOT NULL)""")
        connection.execute("DELETE FROM footprint_candidate_events WHERE source_run_id = ? AND candidate_id LIKE 'profile-mean-reversion:%'", [source_run_id])
        if rows:
            connection.executemany("INSERT INTO footprint_candidate_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    return len(rows)


def _metric(row: tuple[object, ...]) -> dict[str, object]:
    count = int(row[1])
    return {"observations": count, "active_observations": count, "active_rate": 1.0,
        "gross_return": {"sum": float(row[2]), "mean": float(row[3])}, "net_return": {"sum": float(row[4]), "mean": float(row[5])},
        "cost": {"sum": float(row[6]), "mean": float(row[7])}, "tail": {"net_q01": float(row[8]), "net_q05": float(row[9])}}


def _aggregate(connection: duckdb.DuckDBPyConnection, source_run_id: str, windows: list[tuple[str, int, int, int]], cost: float) -> dict[str, dict[str, dict[str, object]]]:
    values = ", ".join("(?, ?, ?, ?)" for _ in windows)
    result = connection.execute(f"""WITH windows(window_id,start_ms,end_ms,realized_by_ms) AS (VALUES {values}), returns AS (
        SELECT windows.window_id, events.candidate_id, events.side * (events.markout_price / events.entry_price - 1.0) AS gross_return,
        events.side * (events.markout_price / events.entry_price - 1.0) - ? AS net_return
        FROM footprint_candidate_events AS events JOIN windows ON events.decision_time_ms >= windows.start_ms
          AND events.decision_time_ms < windows.end_ms AND events.markout_time_ms <= windows.realized_by_ms
        WHERE events.source_run_id = ? AND events.candidate_id LIKE 'profile-mean-reversion:%')
        SELECT window_id,candidate_id,count(*)::BIGINT,sum(gross_return),avg(gross_return),sum(net_return),avg(net_return),
        sum(gross_return-net_return),avg(gross_return-net_return),quantile_cont(net_return,.01),quantile_cont(net_return,.05)
        FROM returns GROUP BY 1,2 ORDER BY 1,2""", [value for item in windows for value in item] + [cost, source_run_id]).fetchall()
    output = {str(window): {} for window, *_ in windows}
    for row in result:
        output[str(row[0])][str(row[1])] = _metric(row[1:])
    return output


def _rank(metrics: Mapping[str, object], candidate_id: str) -> tuple[float, float, int, str]:
    return (-float(metrics["net_return"]["mean"]), -float(metrics["tail"]["net_q05"]), -int(metrics["active_observations"]), candidate_id)  # type: ignore[index]


def _zero(observations: int) -> dict[str, object]:
    return {"observations": observations, "active_observations": 0, "active_rate": 0.0, "gross_return": {"sum": 0.0, "mean": 0.0}, "net_return": {"sum": 0.0, "mean": 0.0}, "cost": {"sum": 0.0, "mean": 0.0}, "tail": {"net_q01": 0.0, "net_q05": 0.0}}


def run_profile_tournament(duckdb_path: str | Path, source_run_id: str, *, output_directory: str | Path = "results/profile-tournament", config: ProfileTournamentConfig = ProfileTournamentConfig()) -> ProfileTournamentResult:
    """Materialize the fixed causal grid, select only on expanding training, and gate one locked holdout."""
    if not isinstance(config, ProfileTournamentConfig):
        raise TypeError("config must be a ProfileTournamentConfig")
    if not isinstance(source_run_id, str) or not source_run_id.strip():
        raise ValueError("source_run_id must be a non-empty string")
    database = Path(duckdb_path).resolve()
    connection = duckdb.connect(str(database))
    try:
        market, symbol, manifest = _source_run(connection, source_run_id, config.bar_definition_id)
        materialized = _materialize(connection, source_run_id, symbol, config)
        candidates = tuple(row[0] for row in connection.execute("SELECT DISTINCT candidate_id FROM footprint_candidate_events WHERE source_run_id = ? AND candidate_id LIKE 'profile-mean-reversion:%' ORDER BY 1", [source_run_id]).fetchall())
        timeline = np.asarray([row[0] for row in connection.execute("SELECT DISTINCT decision_time_ms FROM footprint_candidate_events WHERE source_run_id = ? AND candidate_id LIKE 'profile-mean-reversion:%' ORDER BY 1", [source_run_id]).fetchall()], dtype=np.int64)
        try:
            splits = generate_walk_forward_splits(timeline, WalkForwardConfig(mode="expanding", min_train_samples=config.min_train_decisions, test_samples=config.test_decisions, embargo_samples=0, lookahead_samples=1), market_id=f"{market}:{symbol}")
            split_error: str | None = None
        except ValueError as error:
            splits, split_error = (), str(error)
        windows: list[tuple[str, int, int, int]] = []
        fold_windows: list[tuple[int, int, int, int, int]] = []
        for split in splits:
            train_start, train_end = int(timeline[split.train_indices[0]]), int(timeline[int(split.train_indices[-1]) + 1])
            test_start = int(timeline[split.test_indices[0]]); stop = int(split.test_indices[-1]) + 1
            test_end = int(timeline[stop]) if stop < timeline.size else int(timeline[-1]) + 1
            fold_windows.append((split.fold, train_start, train_end, test_start, test_end))
            windows.extend(((f"fold-{split.fold}-train", train_start, train_end, test_start), (f"fold-{split.fold}-test", test_start, test_end, test_end)))
        if timeline.size:
            windows.extend((("final-train", int(timeline[0]), _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_START_MS), ("locked-holdout", _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE)))
            evaluations = _aggregate(connection, source_run_id, windows, config.round_trip_cost_bps / _BPS_PER_RETURN)
        else:
            evaluations = {}
    finally:
        connection.close()
    manifest_hash = sha256(manifest.encode()).hexdigest()
    identity = {"kind": "profile_mean_reversion_tournament", "duckdb_path": str(database), "source_run_id": source_run_id, "source_manifest_sha256": manifest_hash, "config": asdict(config), "grid": [asdict(item) for item in PROFILE_MEAN_REVERSION_GRID], "locked_holdout": [_LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE]}
    run_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(); output = Path(output_directory)
    folds: list[dict[str, object]] = []; selected_ids: list[str] = []; failures: list[str] = []
    for fold, train_start, train_end, test_start, test_end in fold_windows:
        train = evaluations.get(f"fold-{fold}-train", {})
        if not train: failures.append(f"fold {fold} has no candidate with causally realized train markouts"); continue
        selected_id, train_metrics = min(train.items(), key=lambda item: _rank(item[1], item[0])); test = evaluations.get(f"fold-{fold}-test", {}).get(selected_id)
        if test is None: failures.append(f"fold {fold} selected candidate has no complete OOS markouts"); continue
        folds.append({"fold": fold, "train_window": {"start_time_ms": train_start, "end_time_ms_exclusive": train_end}, "test_window": {"start_time_ms": test_start, "end_time_ms_exclusive": test_end}, "selection": {"scope": "train_only", "candidate_id": selected_id, "train_metrics": train_metrics}, "out_of_sample": {"signal_metrics": test, "baseline_metrics": _zero(int(test["observations"]))}}); selected_ids.append(selected_id)
    final = evaluations.get("final-train", {}); ranked = [{"candidate_id": candidate, "train_metrics": metrics} for candidate, metrics in final.items()]
    ranked.sort(key=lambda item: _rank(item["train_metrics"], str(item["candidate_id"])))
    for rank, item in enumerate(ranked, 1): item["rank"] = rank
    rejected = [{"candidate_id": candidate, "reason": "no causally realized pre-holdout train events"} for candidate in candidates if candidate not in final] + [{"candidate_id": str(item["candidate_id"]), "reason": "not selected by pre-holdout train ranking"} for item in ranked[1:]]
    reasons: list[str] = []
    if split_error: reasons.append(f"inadequate chronological OOS folds: {split_error}")
    elif len(splits) < config.min_folds: reasons.append(f"inadequate chronological OOS folds: found {len(splits)}, require {config.min_folds}")
    reasons.extend(failures)
    selection: dict[str, object] | None = None; evaluation: dict[str, object] | None = None
    if not ranked: reasons.append("no candidate has causally realized pre-holdout train events")
    else:
        selected = ranked[0]; selected_id = str(selected["candidate_id"]); selection = {"scope": "train_only", "candidate_id": selected_id, "train_metrics": selected["train_metrics"]}; holdout = evaluations.get("locked-holdout", {}).get(selected_id)
        if holdout is None: reasons.append("train-selected candidate has no completely realized locked-holdout events")
        else:
            active = int(holdout["active_observations"]); net = float(holdout["net_return"]["mean"]); tail = float(holdout["tail"]["net_q05"])  # type: ignore[index]
            if active < config.min_holdout_active_events: reasons.append(f"locked holdout active events {active} did not meet the positive activity gate of {config.min_holdout_active_events}")
            if net <= max(0.0, config.minimum_holdout_net_return): reasons.append("locked holdout mean net return did not pass the positive net-return gate")
            if tail <= max(0.0, config.minimum_holdout_tail_return): reasons.append("locked holdout net-return lower tail did not pass the positive tail gate")
            evaluation = {"signal_metrics": holdout, "baseline_metrics": _zero(int(holdout["observations"])), "comparison": {"mean_net_return_difference": net}}
    verdict = "accepted" if not reasons and ranked else "rejected"; accepted = str(ranked[0]["candidate_id"]) if verdict == "accepted" else None
    common: dict[str, object] = {"run_id": run_id, "kind": "profile_mean_reversion_tournament", "protocol": "expanding_train_only_oos_then_locked_holdout", "market": {"market_type": market, "symbol": symbol}, "source_run": {"id": source_run_id, "duckdb_path": str(database), "source_manifest_sha256": manifest_hash}, "configuration": asdict(config), "parameter_grid": [asdict(item) for item in PROFILE_MEAN_REVERSION_GRID], "materialization": {"events": materialized, "entry_price": "closed_bar_volume_weighted_cell_price", "markout_horizon_ms": config.markout_horizon_ms}, "cost_assumptions": {"half_spread_bps": config.half_spread_bps, "fee_bps": config.fee_bps, "round_trip_cost_bps": config.round_trip_cost_bps}, "folds": folds, "selected_candidate_ids": selected_ids, "ranked_candidates": ranked}
    ranked_path = output / f"{run_id}.ranked.json"; _persist(ranked_path, common)
    artifact = {**common, "verdict": verdict, "reasons": reasons, "accepted_candidate_id": accepted, "locked_holdout": {"start_time_ms": _LOCKED_HOLDOUT_START_MS, "end_time_ms_exclusive": _LOCKED_HOLDOUT_END_MS_EXCLUSIVE, "selection": selection, "evaluation": evaluation}, "rejected_candidates": rejected}
    artifact_path = output / f"{run_id}.json"; _persist(artifact_path, artifact); rejected_path: Path | None = None
    if verdict == "rejected": rejected_path = output / f"{run_id}.rejected.json"; _persist(rejected_path, artifact)
    return ProfileTournamentResult(run_id, artifact_path, ranked_path, rejected_path, verdict, tuple(reasons), tuple(selected_ids), accepted)


__all__ = ["ProfileTournamentConfig", "ProfileTournamentResult", "run_profile_tournament"]
