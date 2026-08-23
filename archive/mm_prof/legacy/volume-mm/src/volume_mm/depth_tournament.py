"""Train-only tournament for causally aligned sampled-depth quote controls.

The source ``bookDepth`` feed is side-less sampled aggregate liquidity.  It may
control a quote spread, but it cannot create a directional position.  This
runner consequently records its zero directional gross return explicitly,
charges the same fixed two-sided cost to every fresh candidate event, and keeps
missing/stale ASOF alignments as skipped coverage rather than inventing depth.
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

from .depth_strategy import DepthLiquidityParameters, SAMPLED_DEPTH_LIQUIDITY_GRID
from .walkforward import WalkForwardConfig, generate_walk_forward_splits


_BPS_PER_RETURN = 10_000.0
_MINUTE_MS = 60_000
_LOCKED_HOLDOUT_START_MS = int(datetime(2026, 7, 10, tzinfo=timezone.utc).timestamp() * 1_000)
_LOCKED_HOLDOUT_END_MS_EXCLUSIVE = int(datetime(2026, 8, 9, tzinfo=timezone.utc).timestamp() * 1_000)
_BAR_COLUMNS = {
    "run_id", "market_type", "symbol", "minute_start_time_ms", "close", "venue", "source_sha256",
}
_DEPTH_COLUMNS = {
    "market_type", "symbol", "event_time_ms", "percentage", "aggregate_base_qty", "venue", "source_sha256",
}


@dataclass(frozen=True, slots=True)
class DepthTournamentConfig:
    """Predeclared depth grid, chronological protocol, and fixed execution cost.

    The parameter grid is intentionally not configurable: choosing a threshold
    after observing OOS or holdout returns would invalidate the tournament.
    ``min_*_decisions`` count source minute decisions, including those skipped
    for missing or stale depth, so coverage cannot alter fold boundaries.
    """

    min_train_decisions: int = 10_000
    test_decisions: int = 2_000
    min_folds: int = 2
    half_spread_bps: float = 0.5
    fee_bps: float = 0.5
    min_holdout_active_events: int = 1
    minimum_holdout_net_return: float = 0.0
    minimum_holdout_tail_return: float = 0.0

    def __post_init__(self) -> None:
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
        """Fixed entry-plus-exit friction charged to each active event."""
        return 2.0 * (self.half_spread_bps + self.fee_bps)


@dataclass(frozen=True, slots=True)
class DepthTournamentResult:
    """Persisted verdict for one bar run and one immutable ancillary store."""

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
        if (self.verdict == "accepted") != (self.accepted_candidate_id is not None):
            raise ValueError("accepted candidate must agree with tournament verdict")


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _columns(connection: duckdb.DuckDBPyConnection, relation: str, required: set[str]) -> None:
    _schema, separator, _table = relation.partition(".")
    relation_name = relation if separator else _schema
    pragma = "SELECT * FROM pragma_table_info(?)"
    try:
        existing = {str(row[1]) for row in connection.execute(pragma, [relation_name]).fetchall()}
    except duckdb.Error as error:
        raise ValueError(f"required relation is unavailable: {relation}") from error
    missing = sorted(required - existing)
    if missing:
        raise ValueError(f"{relation} lacks required columns: {', '.join(missing)}")


def _candidate_id(parameters: DepthLiquidityParameters) -> str:
    return (
        f"sampled-depth-pct={parameters.depth_percentage:g};max-age-ms={parameters.max_age_ms};"
        f"thin={parameters.thin_depth_base_qty:g};deep={parameters.deep_depth_base_qty:g};"
        f"horizon-bars={parameters.forward_horizon_bars}"
    )


def _metric(row: tuple[object, ...]) -> dict[str, object]:
    observations = int(row[1])
    if observations <= 0:
        raise ValueError("metrics require active observations")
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


def _rank(metrics: Mapping[str, object], candidate_id: str) -> tuple[float, float, int, str]:
    return (
        -float(metrics["net_return"]["mean"]),  # type: ignore[index]
        -float(metrics["tail"]["net_q05"]),  # type: ignore[index]
        -int(metrics["active_observations"]),
        candidate_id,
    )


def _source_run(connection: duckdb.DuckDBPyConnection, bar_run_id: str) -> tuple[str, str, str]:
    _columns(connection, "research_bars", _BAR_COLUMNS)
    try:
        groups = connection.execute(
            """SELECT market_type, symbol, count(*), count(DISTINCT venue), count(DISTINCT source_sha256)
               FROM research_bars WHERE run_id = ? GROUP BY market_type, symbol""",
            [bar_run_id],
        ).fetchall()
    except duckdb.Error as error:
        raise ValueError("source-auditable minute bars cannot be read") from error
    if len(groups) != 1:
        raise ValueError("bar_run_id must identify exactly one market and symbol")
    market, symbol, count, venue_count, source_count = groups[0]
    if (str(market), str(symbol)) != ("um", "BTCUSDT"):
        raise ValueError("depth tournament accepts only BTCUSDT UM minute bars")
    if int(count) <= 0 or int(venue_count) != 1 or int(source_count) <= 0:
        raise ValueError("minute bars lack source-auditable market lineage")
    hashes = [str(row[0]) for row in connection.execute(
        "SELECT DISTINCT source_sha256 FROM research_bars WHERE run_id = ? ORDER BY source_sha256", [bar_run_id]
    ).fetchall()]
    if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value) for value in hashes):
        raise ValueError("minute bars lack SHA-256 source lineage")
    return str(market), str(symbol), sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def _depth_lineage(connection: duckdb.DuckDBPyConnection, market: str, symbol: str) -> tuple[str, int]:
    """Return the immutable lineage digest for every available depth source."""
    _columns(connection, "ancillary.ancillary_depth_samples", _DEPTH_COLUMNS)
    try:
        hashes = [
            str(row[0])
            for row in connection.execute(
                """SELECT DISTINCT source_sha256 FROM ancillary.ancillary_depth_samples
                   WHERE market_type = ? AND symbol = ? ORDER BY source_sha256""",
                [market, symbol],
            ).fetchall()
        ]
    except duckdb.Error as error:
        raise ValueError("source-lineaged ancillary depth cannot be read") from error
    if any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value) for value in hashes):
        raise ValueError("ancillary depth lacks SHA-256 source lineage")
    return sha256("\n".join(hashes).encode("utf-8")).hexdigest(), len(hashes)


def _build_events(
    connection: duckdb.DuckDBPyConnection, bar_run_id: str, market: str, symbol: str
) -> tuple[tuple[str, ...], np.ndarray, dict[str, dict[str, int]]]:
    """Build temp candidate events with a strictly past ASOF depth lookup.

    ``depth_tournament_events`` contains only fresh depth rows.  The companion
    coverage table retains missing/stale counts for every candidate and window;
    skipped observations can therefore never become synthetic zero depth or PnL.
    """
    _columns(connection, "ancillary.ancillary_depth_samples", _DEPTH_COLUMNS)
    connection.execute("""CREATE TEMP TABLE depth_tournament_decisions AS
        WITH bars AS (
            SELECT minute_start_time_ms, close,
                   lead(close, 5) OVER (ORDER BY minute_start_time_ms) AS forward_price,
                   lead(minute_start_time_ms, 5) OVER (ORDER BY minute_start_time_ms) AS forward_minute_start_ms
            FROM research_bars
            WHERE run_id = ? AND market_type = ? AND symbol = ?
        )
        SELECT minute_start_time_ms + ? AS decision_time_ms,
               forward_minute_start_ms + ? AS markout_time_ms,
               close AS entry_price, forward_price
        FROM bars
        WHERE forward_price IS NOT NULL AND forward_minute_start_ms IS NOT NULL
              AND isfinite(close) AND close > 0.0 AND isfinite(forward_price) AND forward_price > 0.0
        ORDER BY decision_time_ms""", [bar_run_id, market, symbol, _MINUTE_MS, _MINUTE_MS])
    timeline = np.asarray([int(row[0]) for row in connection.execute(
        "SELECT decision_time_ms FROM depth_tournament_decisions ORDER BY decision_time_ms"
    ).fetchall()], dtype=np.int64)
    if timeline.size == 0:
        raise ValueError("minute-bar run has no complete forward markouts")
    connection.execute("""CREATE TEMP TABLE depth_tournament_events (
        candidate_id VARCHAR NOT NULL, decision_time_ms BIGINT NOT NULL, markout_time_ms BIGINT NOT NULL,
        entry_price DOUBLE NOT NULL, markout_price DOUBLE NOT NULL
    )""")
    connection.execute("""CREATE TEMP TABLE depth_tournament_coverage (
        candidate_id VARCHAR NOT NULL, decision_time_ms BIGINT NOT NULL, coverage_state VARCHAR NOT NULL
    )""")
    candidate_ids: list[str] = []
    coverage: dict[str, dict[str, int]] = {}
    for parameters in SAMPLED_DEPTH_LIQUIDITY_GRID:
        candidate_id = _candidate_id(parameters)
        candidate_ids.append(candidate_id)
        # Signed source bands are selected exactly.  In particular, neither
        # absolute-value matching nor an inferred nearest percentage can turn a
        # negative or absent band into this predeclared positive candidate.
        # The LATERAL relation is deliberately bounded to records known at the
        # closed-bar decision time.  No future depth sample can satisfy this ASOF.
        connection.execute(
            """INSERT INTO depth_tournament_coverage
               WITH aligned AS (
                   SELECT decisions.*, sample.event_time_ms AS depth_time_ms
                   FROM depth_tournament_decisions AS decisions
                   LEFT JOIN LATERAL (
                       SELECT event_time_ms FROM ancillary.ancillary_depth_samples
                       WHERE market_type = ? AND symbol = ? AND percentage = ?
                             AND event_time_ms <= decisions.decision_time_ms
                       ORDER BY event_time_ms DESC LIMIT 1
                   ) AS sample ON true
               )
               SELECT ?, decision_time_ms,
                      CASE WHEN depth_time_ms IS NULL THEN 'missing'
                           WHEN decision_time_ms - depth_time_ms > ? THEN 'stale'
                           ELSE 'fresh' END
               FROM aligned""",
            [market, symbol, parameters.depth_percentage, candidate_id, parameters.max_age_ms],
        )
        connection.execute(
            """INSERT INTO depth_tournament_events
               SELECT coverage.candidate_id, decisions.decision_time_ms, decisions.markout_time_ms,
                      decisions.entry_price, decisions.forward_price
               FROM depth_tournament_coverage AS coverage
               INNER JOIN depth_tournament_decisions AS decisions USING (decision_time_ms)
               WHERE coverage.candidate_id = ? AND coverage.coverage_state = 'fresh'""",
            [candidate_id],
        )
        rows = connection.execute(
            """SELECT coverage_state, count(*) FROM depth_tournament_coverage
               WHERE candidate_id = ? GROUP BY coverage_state""", [candidate_id]
        ).fetchall()
        counts = {str(state): int(count) for state, count in rows}
        coverage[candidate_id] = {state: counts.get(state, 0) for state in ("fresh", "missing", "stale")}
    return tuple(candidate_ids), timeline, coverage


def _aggregate(
    connection: duckdb.DuckDBPyConnection,
    windows: list[tuple[str, int, int, int]],
    *,
    cost_return: float,
) -> dict[str, dict[str, dict[str, object]]]:
    if not windows:
        return {}
    values = ", ".join("(?, ?, ?, ?)" for _ in windows)
    values_parameters: list[object] = [value for window in windows for value in window]
    rows = connection.execute(
        f"""WITH windows(window_id, start_ms, end_ms, realized_by_ms) AS (VALUES {values}),
        returns AS (
            SELECT windows.window_id, events.candidate_id,
                   0.0 AS gross_return, -? AS net_return
            FROM depth_tournament_events AS events
            INNER JOIN windows ON events.decision_time_ms >= windows.start_ms
                         AND events.decision_time_ms < windows.end_ms
                         AND events.markout_time_ms <= windows.realized_by_ms
        )
        SELECT window_id, candidate_id, count(*)::BIGINT, sum(gross_return), avg(gross_return),
               sum(net_return), avg(net_return), sum(gross_return - net_return), avg(gross_return - net_return),
               quantile_cont(net_return, 0.01), quantile_cont(net_return, 0.05)
        FROM returns GROUP BY window_id, candidate_id ORDER BY window_id, candidate_id""",
        [*values_parameters, cost_return],
    ).fetchall()
    output: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        output.setdefault(str(row[0]), {})[str(row[1])] = _metric(row[1:])
    return output


def _coverage_for_window(
    connection: duckdb.DuckDBPyConnection, candidate_id: str, start_ms: int, end_ms: int
) -> dict[str, int]:
    rows = connection.execute(
        """SELECT coverage_state, count(*) FROM depth_tournament_coverage
           WHERE candidate_id = ? AND decision_time_ms >= ? AND decision_time_ms < ?
           GROUP BY coverage_state""", [candidate_id, start_ms, end_ms]
    ).fetchall()
    values = {str(state): int(count) for state, count in rows}
    return {state: values.get(state, 0) for state in ("fresh", "missing", "stale")}


def _holdout_reasons(config: DepthTournamentConfig, metrics: Mapping[str, object]) -> list[str]:
    reasons: list[str] = []
    active = int(metrics["active_observations"])
    if active < config.min_holdout_active_events:
        reasons.append(f"locked holdout active events {active} did not meet the positive activity gate of {config.min_holdout_active_events}")
    if float(metrics["net_return"]["mean"]) <= max(0.0, config.minimum_holdout_net_return):  # type: ignore[index]
        reasons.append("locked holdout mean net return did not pass the positive net-return gate")
    if float(metrics["tail"]["net_q05"]) <= max(0.0, config.minimum_holdout_tail_return):  # type: ignore[index]
        reasons.append("locked holdout net-return lower tail did not pass the positive tail gate")
    return reasons


def run_depth_tournament(
    minute_bars_duckdb_path: str | Path,
    ancillary_duckdb_path: str | Path,
    bar_run_id: str,
    *,
    output_directory: str | Path,
    config: DepthTournamentConfig = DepthTournamentConfig(),
) -> DepthTournamentResult:
    """Evaluate the fixed sampled-depth grid with train-only/OOS/locked holdout.

    The minute-bar source is read from ``minute_bars_duckdb_path`` and the
    source-lineaged ancillary depth relation is attached read-only.  Depth is
    joined ASOF at each closed-bar decision.  Missing and stale candidates are
    persisted as skipped coverage and excluded before all return aggregation.
    """
    if not isinstance(config, DepthTournamentConfig):
        raise TypeError("config must be a DepthTournamentConfig")
    if not isinstance(bar_run_id, str) or not bar_run_id.strip():
        raise ValueError("bar_run_id must be a non-empty string")
    bars_path = Path(minute_bars_duckdb_path).resolve()
    ancillary_path = Path(ancillary_duckdb_path).resolve()
    try:
        connection = duckdb.connect(str(bars_path), read_only=True)
    except duckdb.Error as error:
        raise ValueError("minute_bars_duckdb_path must reference a readable DuckDB database") from error
    try:
        try:
            escaped_ancillary_path = str(ancillary_path).replace("'", "''")
            connection.execute(f"ATTACH '{escaped_ancillary_path}' AS ancillary (READ_ONLY)")
        except duckdb.Error as error:
            raise ValueError("ancillary_duckdb_path must reference a readable DuckDB database") from error
        market, symbol, bar_lineage_sha256 = _source_run(connection, bar_run_id)
        depth_lineage_sha256, depth_source_count = _depth_lineage(connection, market, symbol)
        candidate_ids, timeline, overall_coverage = _build_events(connection, bar_run_id, market, symbol)
        try:
            splits = generate_walk_forward_splits(
                timeline,
                WalkForwardConfig(mode="expanding", min_train_samples=config.min_train_decisions,
                                  test_samples=config.test_decisions, embargo_samples=0, lookahead_samples=1),
                market_id=f"{market}:{symbol}",
            )
        except ValueError as error:
            splits = ()
            split_error = str(error)
        else:
            split_error = None
        fold_windows: list[tuple[int, int, int, int, int]] = []
        windows: list[tuple[str, int, int, int]] = []
        for split in splits:
            train_start = int(timeline[split.train_indices[0]])
            train_end = int(timeline[int(split.train_indices[-1]) + 1])
            test_start = int(timeline[split.test_indices[0]])
            test_stop = int(split.test_indices[-1]) + 1
            test_end = int(timeline[test_stop]) if test_stop < timeline.size else int(timeline[-1]) + 1
            fold_windows.append((split.fold, train_start, train_end, test_start, test_end))
            windows.extend(((f"fold-{split.fold}-train", train_start, train_end, test_start),
                            (f"fold-{split.fold}-test", test_start, test_end, test_end)))
        windows.extend((("final-train", int(timeline[0]), _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_START_MS),
                        ("locked-holdout", _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE,
                         _LOCKED_HOLDOUT_END_MS_EXCLUSIVE)))
        evaluations = _aggregate(connection, windows, cost_return=config.round_trip_cost_bps / _BPS_PER_RETURN)

        folds: list[dict[str, object]] = []
        selected_ids: list[str] = []
        fold_failures: list[str] = []
        for fold, train_start, train_end, test_start, test_end in fold_windows:
            candidates = list(evaluations.get(f"fold-{fold}-train", {}).items())
            if not candidates:
                fold_failures.append(f"fold {fold} has no fresh candidate with causally realized train markouts")
                continue
            selected_id, train_metrics = min(candidates, key=lambda item: _rank(item[1], item[0]))
            test_metrics = evaluations.get(f"fold-{fold}-test", {}).get(selected_id)
            if test_metrics is None:
                fold_failures.append(f"fold {fold} selected candidate has no fresh complete OOS markouts")
                continue
            folds.append({"fold": fold,
                "train_window": {"start_time_ms": train_start, "end_time_ms_exclusive": train_end},
                "test_window": {"start_time_ms": test_start, "end_time_ms_exclusive": test_end},
                "selection": {"scope": "train_only", "candidate_id": selected_id, "train_metrics": train_metrics},
                "out_of_sample": {"signal_metrics": test_metrics, "baseline_metrics": _zero_baseline(int(test_metrics["observations"])),
                                  "coverage": _coverage_for_window(connection, selected_id, test_start, test_end)},
            })
            selected_ids.append(selected_id)

        final_train = evaluations.get("final-train", {})
        ranked: list[dict[str, object]] = []
        rejected_candidates: list[dict[str, str]] = []
        for candidate_id in candidate_ids:
            metrics = final_train.get(candidate_id)
            if metrics is None:
                rejected_candidates.append({"candidate_id": candidate_id, "reason": "no fresh causally realized pre-holdout train events"})
            else:
                ranked.append({"candidate_id": candidate_id, "train_metrics": metrics,
                               "train_coverage": _coverage_for_window(connection, candidate_id, int(timeline[0]), _LOCKED_HOLDOUT_START_MS)})
        ranked.sort(key=lambda item: _rank(item["train_metrics"], str(item["candidate_id"])))
        for position, item in enumerate(ranked, start=1):
            item["rank"] = position
        rejected_candidates.extend({"candidate_id": str(item["candidate_id"]), "reason": "not selected by pre-holdout train ranking"} for item in ranked[1:])
        if ranked:
            selected = ranked[0]
            selected_id = str(selected["candidate_id"])
            holdout_metrics = evaluations.get("locked-holdout", {}).get(selected_id)
            final_selection: dict[str, object] | None = {"scope": "train_only", "candidate_id": selected_id,
                                                          "train_metrics": selected["train_metrics"]}
            holdout_coverage = _coverage_for_window(connection, selected_id, _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE)
        else:
            selected_id, holdout_metrics, final_selection, holdout_coverage = None, None, None, None
    finally:
        connection.close()

    identity = {"kind": "sampled_depth_tournament", "minute_bars_duckdb_path": str(bars_path),
                "ancillary_duckdb_path": str(ancillary_path), "bar_run_id": bar_run_id,
                "bar_lineage_sha256": bar_lineage_sha256, "depth_lineage_sha256": depth_lineage_sha256,
                "config": asdict(config), "grid": [asdict(item) for item in SAMPLED_DEPTH_LIQUIDITY_GRID],
                "locked_holdout": [_LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE]}
    run_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    common: dict[str, object] = {"run_id": run_id, "kind": "sampled_depth_tournament",
        "protocol": "expanding_train_only_oos_then_locked_holdout", "market": {"market_type": market, "symbol": symbol},
        "source_run": {"bar_run_id": bar_run_id, "minute_bars_duckdb_path": str(bars_path),
                         "bar_lineage_sha256": bar_lineage_sha256, "ancillary_duckdb_path": str(ancillary_path),
                         "depth_lineage_sha256": depth_lineage_sha256, "depth_source_count": depth_source_count},
        "configuration": asdict(config), "parameter_grid": [asdict(item) for item in SAMPLED_DEPTH_LIQUIDITY_GRID],
        "cost_assumptions": {"half_spread_bps": config.half_spread_bps, "fee_bps": config.fee_bps,
                              "round_trip_cost_bps": config.round_trip_cost_bps},
        "coverage": {"policy": "missing_and_stale_depth_are_skipped_not_zero_filled", "by_candidate": overall_coverage},
        "gates": {"status": "skipped", "skipped_coverage_states": ["missing", "stale"]},
        "folds": folds, "selected_candidate_ids": selected_ids, "ranked_candidates": ranked,
        "locked_holdout": {"start_time_ms": _LOCKED_HOLDOUT_START_MS,
                            "end_time_ms_exclusive": _LOCKED_HOLDOUT_END_MS_EXCLUSIVE}}
    output = Path(output_directory)
    ranked_path = output / f"{run_id}.ranked.json"
    _persist(ranked_path, common)

    reasons: list[str] = []
    if split_error is not None:
        reasons.append(f"inadequate chronological OOS folds: {split_error}")
    elif len(splits) < config.min_folds:
        reasons.append(f"inadequate chronological OOS folds: found {len(splits)}, require {config.min_folds}")
    elif fold_failures:
        reasons.extend(fold_failures)
    if selected_id is None:
        reasons.append("no candidate has fresh causally realized pre-holdout train events")
        locked_evaluation: dict[str, object] | None = None
    elif holdout_metrics is None:
        reasons.append("train-selected candidate has no fresh completely realized locked-holdout events")
        locked_evaluation = None
    else:
        reasons.extend(_holdout_reasons(config, holdout_metrics))
        locked_evaluation = {"signal_metrics": holdout_metrics,
            "baseline_metrics": _zero_baseline(int(holdout_metrics["observations"])),
            "comparison": {"mean_net_return_difference": float(holdout_metrics["net_return"]["mean"])},
            "coverage": holdout_coverage}
    verdict = "accepted" if not reasons and selected_id is not None else "rejected"
    accepted_candidate_id = selected_id if verdict == "accepted" else None
    artifact: dict[str, object] = {**common, "verdict": verdict, "reasons": reasons,
        "accepted_candidate_id": accepted_candidate_id,
        "locked_holdout": {**common["locked_holdout"], "selection": final_selection, "evaluation": locked_evaluation},
        "rejected_candidates": rejected_candidates}
    artifact_path = output / f"{run_id}.json"
    _persist(artifact_path, artifact)
    rejected_path: Path | None = None
    if verdict == "rejected":
        rejected_path = output / f"{run_id}.rejected.json"
        _persist(rejected_path, artifact)
    return DepthTournamentResult(run_id, artifact_path, ranked_path, rejected_path, verdict, tuple(reasons), tuple(selected_ids), accepted_candidate_id)


__all__ = ["DepthTournamentConfig", "DepthTournamentResult", "run_depth_tournament"]
