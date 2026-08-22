"""Train-selected, strictly OOS order-flow divergence/stall minute-bar research."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np

from .orderflow_strategy import (
    OrderFlowEvaluation,
    OrderFlowMinuteBars,
    OrderFlowParameters,
    evaluate_orderflow_proxy,
)
from .parameter_sweep import ParameterSet, parameter_grid
from .walkforward import WalkForwardConfig, generate_walk_forward_splits

_DAY_MS = 86_400_000
_SIGNAL_ID = "minute_bar_delta_divergence_stall_quote_skew_proxy"

_MINUTE_MS = 60_000
_BASELINE_ID = "zero_signal_zero_inventory"


@dataclass(frozen=True, slots=True)
class OrderFlowExperimentConfig:
    """Predeclared bounded grid and OOS-only rejection rules.

    ``half_spread_bps`` and ``fee_bps`` are fixed throughout the grid so every
    candidate uses the same round-trip cost protocol.
    """

    lookback_bars: tuple[int, ...] = (20, 60)
    delta_zscore_thresholds: tuple[float, ...] = (1.5, 2.0)
    imbalance_thresholds: tuple[float, ...] = (0.50, 0.75)
    price_extension_bps: tuple[float, ...] = (1.0, 3.0)
    holding_horizons_bars: tuple[int, ...] = (1, 3, 5)
    half_spread_bps: float = 0.5
    fee_bps: float = 0.5
    min_coverage_ms: int = 14 * _DAY_MS
    min_train_bars: int = 2_000
    test_bars: int = 1_000
    min_folds: int = 2
    min_oos_active_samples: int = 100
    minimum_oos_mean_net_return: float = 0.0
    minimum_oos_active_lower_tail: float = -0.01

    def __post_init__(self) -> None:
        for name in ("lookback_bars", "holding_horizons_bars"):
            values = tuple(getattr(self, name))
            if not values or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
                raise ValueError(f"{name} must contain positive integers")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
            object.__setattr__(self, name, values)
        for name in ("delta_zscore_thresholds", "imbalance_thresholds", "price_extension_bps"):
            values = tuple(float(value) for value in getattr(self, name))
            if not values or any(not isfinite(value) or value <= 0.0 for value in values):
                raise ValueError(f"{name} must contain finite positive values")
            if name == "imbalance_thresholds" and any(value > 1.0 for value in values):
                raise ValueError("imbalance_thresholds must not exceed 1")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
            object.__setattr__(self, name, values)
        for name in ("half_spread_bps", "fee_bps", "minimum_oos_mean_net_return", "minimum_oos_active_lower_tail"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if name in ("half_spread_bps", "fee_bps") and float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("min_coverage_ms", "min_train_bars", "test_bars", "min_folds", "min_oos_active_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.parameter_count > 128:
            raise ValueError("predeclared parameter grid must contain at most 128 configurations")

    @property
    def parameter_count(self) -> int:
        return (
            len(self.lookback_bars)
            * len(self.delta_zscore_thresholds)
            * len(self.imbalance_thresholds)
            * len(self.price_extension_bps)
            * len(self.holding_horizons_bars)
        )


@dataclass(frozen=True, slots=True)
class OrderFlowExperimentResult:
    """The persisted artifact location and its strict OOS verdict."""

    run_id: str
    artifact_path: Path
    verdict: str
    reasons: tuple[str, ...]
    selected_parameter_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.run_id) != 64 or any(character not in "0123456789abcdef" for character in self.run_id):
            raise ValueError("run_id must be a SHA-256 hex digest")
        if self.verdict not in {"accepted", "rejected"}:
            raise ValueError("verdict must be accepted or rejected")


def _source_manifest(source_manifest: str | Path | Mapping[str, object]) -> tuple[str, str, tuple[dict[str, str], ...]]:
    if isinstance(source_manifest, (str, Path)):
        path = Path(source_manifest)
        try:
            raw_bytes = path.read_bytes()
            raw = json.loads(raw_bytes)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("source_manifest must reference readable JSON") from error
        reference = str(path.resolve())
    elif isinstance(source_manifest, Mapping):
        raw = dict(source_manifest)
        try:
            raw_bytes = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError("inline source_manifest must be JSON serializable") from error
        reference_value = raw.get("reference", "inline")
        if not isinstance(reference_value, str) or not reference_value.strip():
            raise ValueError("inline source_manifest reference must be non-empty")
        reference = reference_value
    else:
        raise TypeError("source_manifest must be a JSON path or mapping")
    if not isinstance(raw, Mapping) or not isinstance(raw.get("sources"), list) or not raw["sources"]:
        raise ValueError("source_manifest must contain a non-empty sources list")
    sources: list[dict[str, str]] = []
    for source in raw["sources"]:
        if not isinstance(source, Mapping):
            raise ValueError("source_manifest sources must be objects")
        url = source.get("archive_url", source.get("url"))
        checksum = source.get("checksum_sha256", source.get("sha256"))
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            raise ValueError("each source manifest entry needs an HTTP(S) archive_url")
        if not isinstance(checksum, str) or len(checksum) != 64 or any(character not in "0123456789abcdefABCDEF" for character in checksum):
            raise ValueError("each source manifest entry needs a SHA-256 checksum_sha256")
        sources.append({"archive_url": url, "checksum_sha256": checksum.lower()})
    return reference, sha256(raw_bytes).hexdigest(), tuple(sources)


def _parameter_sets(config: OrderFlowExperimentConfig) -> tuple[ParameterSet, ...]:
    return parameter_grid(
        _SIGNAL_ID,
        bar_types=("minute",),
        bar_sizes=(60_000,),
        signal_parameters={
            "lookback_bars": config.lookback_bars,
            "delta_zscore_threshold": config.delta_zscore_thresholds,
            "imbalance_threshold": config.imbalance_thresholds,
            "price_extension_bps": config.price_extension_bps,
            "holding_horizon_bars": config.holding_horizons_bars,
            "half_spread_bps": (config.half_spread_bps,),
            "fee_bps": (config.fee_bps,),
        },
    )


def _parameters(parameter_set: ParameterSet) -> OrderFlowParameters:
    values = dict(parameter_set.parameters)
    return OrderFlowParameters(
        lookback_bars=int(values["lookback_bars"]),
        delta_zscore_threshold=float(values["delta_zscore_threshold"]),
        imbalance_threshold=float(values["imbalance_threshold"]),
        price_extension_bps=float(values["price_extension_bps"]),
        holding_horizon_bars=int(values["holding_horizon_bars"]),
        half_spread_bps=float(values["half_spread_bps"]),
        fee_bps=float(values["fee_bps"]),
    )


def _metrics(evaluation: OrderFlowEvaluation) -> dict[str, object]:
    active = evaluation.position != 0.0
    active_net = evaluation.net_return[active]
    return {
        "observations": int(evaluation.net_return.size),
        "active_observations": int(active.sum()),
        "active_rate": float(active.mean()),
        "gross_return": {"sum": float(evaluation.gross_return.sum()), "mean": float(evaluation.gross_return.mean())},
        "net_return": {"sum": float(evaluation.net_return.sum()), "mean": float(evaluation.net_return.mean())},
        "markout": {
            "mean_active": None if not active.size or not active.any() else float(evaluation.markout[active].mean()),
            "median_active": None if not active.size or not active.any() else float(np.median(evaluation.markout[active])),
        },
        "cost": {"sum": float(evaluation.cost.sum()), "mean": float(evaluation.cost.mean())},
        "tail": {
            "net_q01": float(np.quantile(evaluation.net_return, 0.01)),
            "net_q05": float(np.quantile(evaluation.net_return, 0.05)),
            "active_net_q05": None if not active_net.size else float(np.quantile(active_net, 0.05)),
        },
    }


def _baseline_metrics(observations: int) -> dict[str, object]:
    if observations <= 0:
        raise ValueError("baseline needs positive observation count")
    return {
        "observations": observations,
        "active_observations": 0,
        "active_rate": 0.0,
        "gross_return": {"sum": 0.0, "mean": 0.0},
        "net_return": {"sum": 0.0, "mean": 0.0},
        "markout": {"mean_active": None, "median_active": None},
        "cost": {"sum": 0.0, "mean": 0.0},
        "tail": {"net_q01": 0.0, "net_q05": 0.0, "active_net_q05": None},
    }


def _rank_candidate(candidate: tuple[ParameterSet, OrderFlowEvaluation]) -> tuple[float, float, int, str]:
    metrics = _metrics(candidate[1])
    active_tail = metrics["tail"]["active_net_q05"]  # type: ignore[index]
    return (
        -float(metrics["net_return"]["mean"]),  # type: ignore[index]
        -float("-inf") if active_tail is None else -float(active_tail),
        -int(metrics["active_observations"]),
        candidate[0].parameter_id,
    )


def _locked_window_indices(
    bars: OrderFlowMinuteBars,
    train_end_time_ms: int,
    holdout_start_time_ms: int,
    holdout_end_time_ms_exclusive: int,
) -> tuple[int, int]:
    boundaries = (train_end_time_ms, holdout_start_time_ms, holdout_end_time_ms_exclusive)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in boundaries):
        raise TypeError("locked-holdout boundaries must be integer millisecond timestamps")
    if any(value % _MINUTE_MS for value in boundaries):
        raise ValueError("locked-holdout boundaries must lie on minute boundaries")
    if train_end_time_ms != holdout_start_time_ms:
        raise ValueError("train end and holdout start must be identical to prevent a gap or overlap")
    if holdout_end_time_ms_exclusive <= holdout_start_time_ms:
        raise ValueError("holdout end must be later than holdout start")
    train_stop = int(np.searchsorted(bars.start_time_ms, train_end_time_ms, side="left"))
    holdout_stop = int(np.searchsorted(bars.start_time_ms, holdout_end_time_ms_exclusive, side="left"))
    if train_stop == 0:
        raise ValueError("locked-holdout train window contains no bars")
    if train_stop >= bars.start_time_ms.size or int(bars.start_time_ms[train_stop]) != train_end_time_ms:
        raise ValueError("train end must coincide with an available minute-bar boundary")
    final_boundary = int(bars.start_time_ms[-1]) + _MINUTE_MS
    if holdout_end_time_ms_exclusive > final_boundary:
        raise ValueError("holdout end exceeds available minute-bar coverage")
    if holdout_stop == 0 or (
        holdout_stop < bars.start_time_ms.size
        and int(bars.start_time_ms[holdout_stop]) != holdout_end_time_ms_exclusive
    ):
        raise ValueError("holdout end must coincide with an available minute-bar boundary")
    if holdout_stop <= train_stop:
        raise ValueError("locked holdout must contain at least one minute bar after train")
    return train_stop, holdout_stop


def _strict_holdout_reasons(
    config: OrderFlowExperimentConfig,
    metrics: Mapping[str, object],
    baseline: Mapping[str, object],
) -> list[str]:
    reasons: list[str] = []
    if int(metrics["active_observations"]) < config.min_oos_active_samples:
        reasons.append(f"holdout active observations {metrics['active_observations']} below required {config.min_oos_active_samples}")
    net_mean = float(metrics["net_return"]["mean"])  # type: ignore[index]
    baseline_mean = float(baseline["net_return"]["mean"])  # type: ignore[index]
    if net_mean <= baseline_mean:
        reasons.append("holdout mean net return did not exceed the zero-inventory baseline")
    if net_mean <= config.minimum_oos_mean_net_return:
        reasons.append("holdout mean net return did not exceed the predefined threshold")
    active_tail = metrics["tail"]["active_net_q05"]  # type: ignore[index]
    if active_tail is None or float(active_tail) < config.minimum_oos_active_lower_tail:
        reasons.append("holdout active net-return lower tail fell below the predefined threshold")
    return reasons


def _combined_metrics(evaluations: list[OrderFlowEvaluation]) -> dict[str, object]:
    if not evaluations:
        raise ValueError("at least one OOS evaluation is required")
    return _metrics(OrderFlowEvaluation(
        event_time_ms=np.concatenate([item.event_time_ms for item in evaluations]),
        position=np.concatenate([item.position for item in evaluations]),
        gross_return=np.concatenate([item.gross_return for item in evaluations]),
        net_return=np.concatenate([item.net_return for item in evaluations]),
        markout=np.concatenate([item.markout for item in evaluations]),
        cost=np.concatenate([item.cost for item in evaluations]),
    ))


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _artifact_payload(
    *, run_id: str, verdict: str, reasons: list[str], config: OrderFlowExperimentConfig,
    database: Path, bar_run_id: str, market: str, symbol: str, raw_trade_count: int,
    bars: OrderFlowMinuteBars, manifest_reference: str, manifest_hash: str,
    sources: tuple[dict[str, str], ...], folds: list[dict[str, object]],
    out_of_sample: Mapping[str, object] | None, selected_parameter_ids: list[str],
    protocol: str = "walk_forward", locked_holdout: Mapping[str, object] | None = None,
):
    end_time_ms_exclusive = int(bars.start_time_ms[-1]) + _MINUTE_MS
    return {
        "run_id": run_id,
        "kind": "minute_bar_orderflow_divergence_stall_quote_skew_proxy",
        "protocol": protocol,
        "verdict": verdict,
        "reasons": reasons,
        "signal": {
            "id": _SIGNAL_ID,
            "description": "counterfactual minute-bar delta divergence/stall quote-skew proxy; classified buy/sell imbalance is not absorption",
            "decision_timing": "each decision uses the closed current minute and preceding completed minutes only",
        },
        "baseline": {"id": _BASELINE_ID, "description": "zero signal and zero inventory"},
        "market": {"market_type": market, "symbol": symbol},
        "data": {
            "storage": "duckdb_direct_minute_bars",
            "duckdb_path": str(database),
            "bar_reducer_run_id": bar_run_id,
            "raw_trade_count": raw_trade_count,
            "bar_count": int(bars.start_time_ms.size),
            "start_time_ms": int(bars.start_time_ms[0]),
            "end_time_ms_exclusive": end_time_ms_exclusive,
            "coverage_ms": end_time_ms_exclusive - int(bars.start_time_ms[0]),
            "minute_interval_ms": 60_000,
        },
        "source_manifest": {"reference": manifest_reference, "sha256": manifest_hash, "sources": list(sources)},
        "configuration": asdict(config),
        "locked_holdout": locked_holdout,
        "folds": folds,
        "out_of_sample": out_of_sample,
        "selected_parameter_ids": selected_parameter_ids,
    }


def _evaluate_walk_forward(config: OrderFlowExperimentConfig, bars: OrderFlowMinuteBars, market_id: str) -> tuple[list[dict[str, object]], list[OrderFlowEvaluation], list[str], list[str], int, str | None]:
    try:
        splits = generate_walk_forward_splits(
            bars.start_time_ms,
            WalkForwardConfig(mode="expanding", min_train_samples=config.min_train_bars, test_samples=config.test_bars, embargo_samples=0, lookahead_samples=max(config.holding_horizons_bars)),
            market_id=market_id,
        )
    except ValueError as error:
        return [], [], [], [], 0, str(error)
    parameter_sets = _parameter_sets(config)
    folds: list[dict[str, object]] = []
    evaluations: list[OrderFlowEvaluation] = []
    selected_ids: list[str] = []
    failures: list[str] = []
    for split in splits:
        train_start, train_stop = int(split.train_indices[0]), int(split.train_indices[-1]) + 1
        test_start, test_stop = int(split.test_indices[0]), int(split.test_indices[-1]) + 1
        candidates: list[tuple[ParameterSet, OrderFlowEvaluation]] = []
        for parameter_set in parameter_sets:
            parameters = _parameters(parameter_set)
            try:
                train_evaluation = evaluate_orderflow_proxy(bars, parameters, start_index=train_start, stop_index=train_stop)
            except ValueError:
                continue
            candidates.append((parameter_set, train_evaluation))
        if not candidates:
            failures.append(f"fold {split.fold} has no parameter with complete train markouts")
            continue
        selected, train_evaluation = min(candidates, key=_rank_candidate)
        parameters = _parameters(selected)
        try:
            oos_evaluation = evaluate_orderflow_proxy(bars, parameters, start_index=test_start, stop_index=test_stop)
        except ValueError:
            failures.append(f"fold {split.fold} has no complete OOS markouts")
            continue
        train_end = int(bars.start_time_ms[train_stop - 1]) + _MINUTE_MS
        test_end = int(bars.start_time_ms[test_stop - 1]) + _MINUTE_MS
        folds.append({
            "fold": split.fold,
            "train_window": {"start_time_ms": int(bars.start_time_ms[train_start]), "end_time_ms_exclusive": train_end},
            "test_window": {"start_time_ms": int(bars.start_time_ms[test_start]), "end_time_ms_exclusive": test_end},
            "selection": {"scope": "train_only", "parameter_id": selected.parameter_id, "parameters": dict(selected.parameters), "train_metrics": _metrics(train_evaluation)},
            "out_of_sample": {"signal_metrics": _metrics(oos_evaluation), "baseline_metrics": _baseline_metrics(oos_evaluation.net_return.size)},
        })
        evaluations.append(oos_evaluation)
        selected_ids.append(selected.parameter_id)
    return folds, evaluations, selected_ids, failures, len(splits), None


def run_orderflow_experiment(
    duckdb_path: str | Path,
    bar_reducer_run_id: str,
    *,
    source_manifest: str | Path | Mapping[str, object],
    output_directory: str | Path,
    config: OrderFlowExperimentConfig = OrderFlowExperimentConfig(),
) -> OrderFlowExperimentResult:
    """Run the independently predeclared minute-bar hypothesis against one UM run.

    The database query loads dense minute-bar columns only.  Candidate rankings
    are computed separately in every expanding train partition; each selected
    candidate is then evaluated once in its following held-out partition.
    """

    if not isinstance(config, OrderFlowExperimentConfig):
        raise TypeError("config must be an OrderFlowExperimentConfig")
    if not isinstance(bar_reducer_run_id, str) or not bar_reducer_run_id.strip():
        raise ValueError("bar_reducer_run_id must be a non-empty string")
    database = Path(duckdb_path).resolve()
    manifest_reference, manifest_hash, sources = _source_manifest(source_manifest)
    source_hashes = {source["checksum_sha256"] for source in sources}
    try:
        connection = duckdb.connect(str(database), read_only=True)
    except duckdb.Error as error:
        raise ValueError("duckdb_path must reference a readable DuckDB database") from error
    try:
        run = connection.execute("SELECT market_type, symbol, trade_count, bar_count FROM research_bar_runs WHERE run_id = ?", [bar_reducer_run_id]).fetchone()
        if run is None:
            raise ValueError("bar_reducer_run_id has no persisted research-bar run")
        market, symbol, raw_trade_count, expected_bar_count = run
        if market != "um":
            raise ValueError("order-flow experiment accepts only USDⓈ-M bars")
        groups = connection.execute("SELECT market_type, symbol, count(*) FROM research_bars WHERE run_id = ? GROUP BY market_type, symbol", [bar_reducer_run_id]).fetchall()
        if len(groups) != 1 or tuple(groups[0][:2]) != (market, symbol):
            raise ValueError("research bars must contain exactly one declared market and symbol")
        columns = connection.execute("""SELECT minute_start_time_ms, open, high, low, close, vwap, buy_volume, sell_volume
            FROM research_bars WHERE run_id = ? AND market_type = ? AND symbol = ? ORDER BY minute_start_time_ms""", [bar_reducer_run_id, market, symbol]).fetchnumpy()
        source_rows = connection.execute("SELECT DISTINCT source_sha256 FROM research_bars WHERE run_id = ? AND market_type = ? AND symbol = ?", [bar_reducer_run_id, market, symbol]).fetchall()
    except duckdb.Error as error:
        raise ValueError("research-bar tables are unavailable or unreadable") from error
    finally:
        connection.close()
    bars = OrderFlowMinuteBars(
        start_time_ms=np.asarray(columns["minute_start_time_ms"], dtype=np.int64),
        open=np.asarray(columns["open"], dtype=np.float64), high=np.asarray(columns["high"], dtype=np.float64),
        low=np.asarray(columns["low"], dtype=np.float64), close=np.asarray(columns["close"], dtype=np.float64),
        vwap=np.asarray(columns["vwap"], dtype=np.float64), buy_volume=np.asarray(columns["buy_volume"], dtype=np.float64),
        sell_volume=np.asarray(columns["sell_volume"], dtype=np.float64),
    )
    if bars.start_time_ms.size != int(expected_bar_count):
        raise ValueError("research-bar count does not reconcile to its persisted run")
    bar_source_hashes = {str(row[0]).lower() for row in source_rows}
    if not bar_source_hashes or not bar_source_hashes <= source_hashes:
        raise ValueError("every research-bar source_sha256 must appear in source_manifest")
    identity = {"config": asdict(config), "duckdb_path": str(database), "bar_reducer_run_id": bar_reducer_run_id, "source_manifest_sha256": manifest_hash, "market": market, "symbol": symbol, "bar_count": int(bars.start_time_ms.size), "start_time_ms": int(bars.start_time_ms[0])}
    run_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    output_path = Path(output_directory) / f"{run_id}.json"
    common = {"run_id": run_id, "config": config, "database": database, "bar_run_id": bar_reducer_run_id, "market": str(market), "symbol": str(symbol), "raw_trade_count": int(raw_trade_count), "bars": bars, "manifest_reference": manifest_reference, "manifest_hash": manifest_hash, "sources": sources}
    coverage_ms = int(bars.start_time_ms[-1]) + 60_000 - int(bars.start_time_ms[0])
    if coverage_ms < config.min_coverage_ms:
        reasons = [f"inadequate date coverage: {coverage_ms}ms is below required {config.min_coverage_ms}ms", "no parameter selection or OOS evaluation was performed"]
        _persist(output_path, _artifact_payload(**common, verdict="rejected", reasons=reasons, folds=[], out_of_sample=None, selected_parameter_ids=[]))
        return OrderFlowExperimentResult(run_id, output_path, "rejected", tuple(reasons), ())
    folds, oos, selected_ids, failures, fold_count, split_error = _evaluate_walk_forward(config, bars, f"{market}:{symbol}")
    if split_error is not None:
        reasons = [f"inadequate chronological folds: {split_error}", "no parameter selection or OOS evaluation was performed"]
    elif fold_count < config.min_folds:
        reasons = [f"inadequate chronological folds: found {fold_count}, require {config.min_folds}"]
    elif failures or len(oos) < config.min_folds:
        reasons = failures or [f"only {len(oos)} complete folds were evaluable"]
    else:
        metrics = _combined_metrics(oos)
        reasons = []
        if int(metrics["active_observations"]) < config.min_oos_active_samples:
            reasons.append(f"OOS active observations {metrics['active_observations']} below required {config.min_oos_active_samples}")
        if float(metrics["net_return"]["mean"]) <= config.minimum_oos_mean_net_return:  # type: ignore[index]
            reasons.append("OOS mean net return did not exceed the predefined threshold")
        active_tail = metrics["tail"]["active_net_q05"]  # type: ignore[index]
        if active_tail is None or float(active_tail) < config.minimum_oos_active_lower_tail:
            reasons.append("OOS active net-return lower tail fell below the predefined threshold")
        verdict = "accepted" if not reasons else "rejected"
        _persist(output_path, _artifact_payload(**common, verdict=verdict, reasons=reasons, folds=folds, out_of_sample={"signal_metrics": metrics, "baseline_metrics": _baseline_metrics(int(metrics["observations"]))}, selected_parameter_ids=selected_ids))
        return OrderFlowExperimentResult(run_id, output_path, verdict, tuple(reasons), tuple(selected_ids))
    _persist(output_path, _artifact_payload(**common, verdict="rejected", reasons=reasons, folds=folds, out_of_sample=None, selected_parameter_ids=selected_ids))
    return OrderFlowExperimentResult(run_id, output_path, "rejected", tuple(reasons), tuple(selected_ids))


def run_locked_holdout_orderflow_experiment(
    duckdb_path: str | Path,
    bar_reducer_run_id: str,
    *,
    source_manifest: str | Path | Mapping[str, object],
    output_directory: str | Path,
    train_end_time_ms: int,
    holdout_start_time_ms: int,
    holdout_end_time_ms_exclusive: int,
    config: OrderFlowExperimentConfig = OrderFlowExperimentConfig(),
) -> OrderFlowExperimentResult:
    """Select once on the explicit train interval, then evaluate the locked holdout once.

    The train interval begins at the first persisted bar.  ``train_end_time_ms``
    and ``holdout_start_time_ms`` must be the same minute boundary, so neither
    a gap nor an overlap can introduce an implicit selection window.
    """

    if not isinstance(config, OrderFlowExperimentConfig):
        raise TypeError("config must be an OrderFlowExperimentConfig")
    if not isinstance(bar_reducer_run_id, str) or not bar_reducer_run_id.strip():
        raise ValueError("bar_reducer_run_id must be a non-empty string")
    database = Path(duckdb_path).resolve()
    manifest_reference, manifest_hash, sources = _source_manifest(source_manifest)
    source_hashes = {source["checksum_sha256"] for source in sources}
    try:
        connection = duckdb.connect(str(database), read_only=True)
    except duckdb.Error as error:
        raise ValueError("duckdb_path must reference a readable DuckDB database") from error
    try:
        run = connection.execute(
            "SELECT market_type, symbol, trade_count, bar_count FROM research_bar_runs WHERE run_id = ?",
            [bar_reducer_run_id],
        ).fetchone()
        if run is None:
            raise ValueError("bar_reducer_run_id has no persisted research-bar run")
        market, symbol, raw_trade_count, expected_bar_count = run
        if market != "um":
            raise ValueError("order-flow experiment accepts only USDⓈ-M bars")
        groups = connection.execute(
            "SELECT market_type, symbol, count(*) FROM research_bars WHERE run_id = ? GROUP BY market_type, symbol",
            [bar_reducer_run_id],
        ).fetchall()
        if len(groups) != 1 or tuple(groups[0][:2]) != (market, symbol):
            raise ValueError("research bars must contain exactly one declared market and symbol")
        columns = connection.execute(
            """SELECT minute_start_time_ms, open, high, low, close, vwap, buy_volume, sell_volume
            FROM research_bars WHERE run_id = ? AND market_type = ? AND symbol = ? ORDER BY minute_start_time_ms""",
            [bar_reducer_run_id, market, symbol],
        ).fetchnumpy()
        source_rows = connection.execute(
            "SELECT DISTINCT source_sha256 FROM research_bars WHERE run_id = ? AND market_type = ? AND symbol = ?",
            [bar_reducer_run_id, market, symbol],
        ).fetchall()
    except duckdb.Error as error:
        raise ValueError("research-bar tables are unavailable or unreadable") from error
    finally:
        connection.close()
    bars = OrderFlowMinuteBars(
        start_time_ms=np.asarray(columns["minute_start_time_ms"], dtype=np.int64),
        open=np.asarray(columns["open"], dtype=np.float64),
        high=np.asarray(columns["high"], dtype=np.float64),
        low=np.asarray(columns["low"], dtype=np.float64),
        close=np.asarray(columns["close"], dtype=np.float64),
        vwap=np.asarray(columns["vwap"], dtype=np.float64),
        buy_volume=np.asarray(columns["buy_volume"], dtype=np.float64),
        sell_volume=np.asarray(columns["sell_volume"], dtype=np.float64),
    )
    if bars.start_time_ms.size != int(expected_bar_count):
        raise ValueError("research-bar count does not reconcile to its persisted run")
    bar_source_hashes = {str(row[0]).lower() for row in source_rows}
    if not bar_source_hashes or bar_source_hashes != source_hashes:
        raise ValueError("locked holdout requires research-bar sources to exactly match source_manifest")
    train_stop, holdout_stop = _locked_window_indices(
        bars,
        train_end_time_ms,
        holdout_start_time_ms,
        holdout_end_time_ms_exclusive,
    )
    identity = {
        "protocol": "locked_holdout",
        "config": asdict(config),
        "duckdb_path": str(database),
        "bar_reducer_run_id": bar_reducer_run_id,
        "source_manifest_sha256": manifest_hash,
        "market": market,
        "symbol": symbol,
        "train_end_time_ms": train_end_time_ms,
        "holdout_start_time_ms": holdout_start_time_ms,
        "holdout_end_time_ms_exclusive": holdout_end_time_ms_exclusive,
    }
    run_id = sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    output_path = Path(output_directory) / f"{run_id}.json"
    common = {
        "run_id": run_id,
        "config": config,
        "database": database,
        "bar_run_id": bar_reducer_run_id,
        "market": str(market),
        "symbol": str(symbol),
        "raw_trade_count": int(raw_trade_count),
        "bars": bars,
        "manifest_reference": manifest_reference,
        "manifest_hash": manifest_hash,
        "sources": sources,
    }
    windows = {
        "train_window": {
            "start_time_ms": int(bars.start_time_ms[0]),
            "end_time_ms_exclusive": train_end_time_ms,
            "bar_count": train_stop,
        },
        "holdout_window": {
            "start_time_ms": holdout_start_time_ms,
            "end_time_ms_exclusive": holdout_end_time_ms_exclusive,
            "bar_count": holdout_stop - train_stop,
        },
        "cost_assumptions": {
            "half_spread_bps": config.half_spread_bps,
            "fee_bps": config.fee_bps,
            "round_trip_cost_bps": 2.0 * (config.half_spread_bps + config.fee_bps),
        },
    }
    if train_stop < config.min_train_bars:
        reasons = [
            f"locked train window has {train_stop} bars, require {config.min_train_bars}",
            "no parameter selection or holdout evaluation was performed",
        ]
        _persist(
            output_path,
            _artifact_payload(
                **common,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
                protocol="locked_holdout",
                locked_holdout=windows,
            ),
        )
        return OrderFlowExperimentResult(run_id, output_path, "rejected", tuple(reasons), ())
    if holdout_stop - train_stop <= max(config.holding_horizons_bars):
        reasons = [
            "locked holdout is too short for every predefined holding horizon",
            "no parameter selection or holdout evaluation was performed",
        ]
        _persist(
            output_path,
            _artifact_payload(
                **common,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
                protocol="locked_holdout",
                locked_holdout=windows,
            ),
        )
        return OrderFlowExperimentResult(run_id, output_path, "rejected", tuple(reasons), ())
    candidates: list[tuple[ParameterSet, OrderFlowEvaluation]] = []
    for parameter_set in _parameter_sets(config):
        try:
            train_evaluation = evaluate_orderflow_proxy(
                bars,
                _parameters(parameter_set),
                start_index=0,
                stop_index=train_stop,
            )
        except ValueError:
            continue
        candidates.append((parameter_set, train_evaluation))
    if not candidates:
        reasons = [
            "no predefined parameter set has complete train markouts",
            "no holdout evaluation was performed",
        ]
        _persist(
            output_path,
            _artifact_payload(
                **common,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
                protocol="locked_holdout",
                locked_holdout=windows,
            ),
        )
        return OrderFlowExperimentResult(run_id, output_path, "rejected", tuple(reasons), ())
    selected, train_evaluation = min(candidates, key=_rank_candidate)
    holdout_evaluation = evaluate_orderflow_proxy(
        bars,
        _parameters(selected),
        start_index=train_stop,
        stop_index=holdout_stop,
    )
    signal_metrics = _metrics(holdout_evaluation)
    baseline_metrics = _baseline_metrics(int(signal_metrics["observations"]))
    reasons = _strict_holdout_reasons(config, signal_metrics, baseline_metrics)
    verdict = "accepted" if not reasons else "rejected"
    locked_holdout = {
        **windows,
        "selection": {
            "scope": "train_only",
            "parameter_id": selected.parameter_id,
            "parameters": dict(selected.parameters),
            "train_metrics": _metrics(train_evaluation),
        },
        "evaluation": {
            "count": 1,
            "signal_metrics": signal_metrics,
            "baseline_metrics": baseline_metrics,
            "comparison": {
                "mean_net_return_difference": float(signal_metrics["net_return"]["mean"]) - float(baseline_metrics["net_return"]["mean"]),  # type: ignore[index]
            },
        },
    }
    _persist(
        output_path,
        _artifact_payload(
            **common,
            verdict=verdict,
            reasons=reasons,
            folds=[],
            out_of_sample={"signal_metrics": signal_metrics, "baseline_metrics": baseline_metrics},
            selected_parameter_ids=[selected.parameter_id],
            protocol="locked_holdout",
            locked_holdout=locked_holdout,
        ),
    )
    return OrderFlowExperimentResult(run_id, output_path, verdict, tuple(reasons), (selected.parameter_id,))


__all__ = [
    "OrderFlowExperimentConfig",
    "OrderFlowExperimentResult",
    "run_locked_holdout_orderflow_experiment",
    "run_orderflow_experiment",
]
