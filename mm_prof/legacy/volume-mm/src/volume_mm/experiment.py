"""Chronological, persisted evaluation of a non-executable quote-skew proxy.

The experiment intentionally evaluates counterfactual markouts from normalized
Binance Vision USDⓈ-M trades.  It does not model an order book, fills, or live
orders; an accepted result is out-of-sample research evidence, never permission
to trade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable, Mapping

import duckdb

import numpy as np

from .constants import MarketType
from .models import Trade
from .parameter_sweep import ParameterSet, parameter_grid
from .strategy import ProxyEvaluation, QuoteSkewParameters, TimeBars, build_time_bars, evaluate_quote_skew_proxy
from .walkforward import WalkForwardConfig, generate_walk_forward_splits

_DAY_MS = 86_400_000
_SIGNAL_ID = "profile_vwap_mean_reversion_quote_skew_proxy"
_BASELINE_ID = "zero_signal_zero_inventory"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Bounded, predeclared proxy grid and chronological evaluation controls."""

    bar_sizes_ms: tuple[int, ...] = (60_000, 300_000)
    vwap_deviation_thresholds: tuple[float, ...] = (1.0, 1.5)
    holding_horizons_bars: tuple[int, ...] = (1, 3)
    half_spread_bps: tuple[float, ...] = (0.5, 1.0)
    fee_bps: tuple[float, ...] = (0.5, 1.0)
    vwap_window_bars: int = 20
    min_coverage_ms: int = 14 * _DAY_MS
    min_train_bars: int = 2_000
    test_bars: int = 1_000
    min_folds: int = 2
    min_oos_active_samples: int = 100
    minimum_oos_mean_net_return: float = 0.0
    minimum_oos_lower_tail: float = -0.01

    def __post_init__(self) -> None:
        for name in ("bar_sizes_ms", "holding_horizons_bars"):
            values = tuple(getattr(self, name))
            if not values:
                raise ValueError(f"{name} must not be empty")
            if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
                raise ValueError(f"{name} must contain positive integers")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
            object.__setattr__(self, name, values)
        for name in ("vwap_deviation_thresholds", "half_spread_bps", "fee_bps"):
            values = tuple(float(value) for value in getattr(self, name))
            if not values or any(not isfinite(value) or value < 0.0 for value in values):
                raise ValueError(f"{name} must contain finite non-negative values")
            if name == "vwap_deviation_thresholds" and any(value == 0.0 for value in values):
                raise ValueError("vwap_deviation_thresholds must be positive")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
            object.__setattr__(self, name, values)
        for name in ("vwap_window_bars", "min_coverage_ms", "min_train_bars", "test_bars", "min_folds", "min_oos_active_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("minimum_oos_mean_net_return", "minimum_oos_lower_tail"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.parameter_count > 128:
            raise ValueError("predefined parameter grid must contain at most 128 configurations")

    @property
    def parameter_count(self) -> int:
        return (
            len(self.bar_sizes_ms)
            * len(self.vwap_deviation_thresholds)
            * len(self.holding_horizons_bars)
            * len(self.half_spread_bps)
            * len(self.fee_bps)
        )


@dataclass(frozen=True, slots=True)
class ExperimentRunResult:
    """A persisted immutable artifact and its strictly-OOS verdict."""

    run_id: str
    artifact_path: Path
    verdict: str
    reasons: tuple[str, ...]
    selected_parameter_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.run_id or len(self.run_id) != 64:
            raise ValueError("run_id must be a SHA-256 hex digest")
        if self.verdict not in {"accepted", "rejected"}:
            raise ValueError("verdict must be accepted or rejected")


def _records(trades: Iterable[Trade]) -> tuple[Trade, ...]:
    records = tuple(trades)
    if not records:
        raise ValueError("at least one normalized UM trade is required")
    symbol: str | None = None
    previous_time: int | None = None
    for trade in records:
        if not isinstance(trade, Trade):
            raise TypeError("trades must contain normalized Trade records")
        if trade.market_type is not MarketType.UM:
            raise ValueError("experiment accepts only USDⓈ-M trades")
        if trade.base_qty is None or trade.quote_qty is None:
            raise ValueError("USDⓈ-M trades require base_qty and quote_qty")
        if symbol is None:
            symbol = trade.symbol
        elif trade.symbol != symbol:
            raise ValueError("experiment cannot mix symbols")
        if previous_time is not None and trade.event_time_ms < previous_time:
            raise ValueError("trades must have nondecreasing event_time_ms")
        previous_time = trade.event_time_ms
    return records


def _source_manifest(source_manifest: str | Path | Mapping[str, object]) -> tuple[str, tuple[dict[str, str], ...]]:
    if isinstance(source_manifest, (str, Path)):
        path = Path(source_manifest)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("source_manifest must reference readable JSON") from error
        reference = str(path.resolve())
    elif isinstance(source_manifest, Mapping):
        raw = dict(source_manifest)
        reference_value = raw.get("reference", "inline")
        if not isinstance(reference_value, str) or not reference_value.strip():
            raise ValueError("inline source_manifest reference must be non-empty")
        reference = reference_value
    else:
        raise TypeError("source_manifest must be a JSON path or mapping")
    if not isinstance(raw, Mapping):
        raise ValueError("source_manifest JSON must be an object")
    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("source_manifest must contain a non-empty sources list")
    sources: list[dict[str, str]] = []
    for source in raw_sources:
        if not isinstance(source, Mapping):
            raise ValueError("source_manifest sources must be objects")
        url = source.get("archive_url", source.get("url"))
        checksum = source.get("checksum_sha256", source.get("sha256"))
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            raise ValueError("each source manifest entry needs an HTTP(S) archive_url")
        if not isinstance(checksum, str) or len(checksum) != 64 or any(char not in "0123456789abcdefABCDEF" for char in checksum):
            raise ValueError("each source manifest entry needs a SHA-256 checksum_sha256")
        sources.append({"archive_url": url, "checksum_sha256": checksum.lower()})
    return reference, tuple(sources)


def _parameter_sets(config: ExperimentConfig) -> tuple[ParameterSet, ...]:
    return parameter_grid(
        _SIGNAL_ID,
        bar_types=("time_ms",),
        bar_sizes=config.bar_sizes_ms,
        signal_parameters={
            "fee_bps": config.fee_bps,
            "half_spread_bps": config.half_spread_bps,
            "holding_horizon_bars": config.holding_horizons_bars,
            "vwap_deviation_threshold": config.vwap_deviation_thresholds,
            "vwap_window_bars": (config.vwap_window_bars,),
        },
    )


def _strategy_parameters(parameter_set: ParameterSet) -> QuoteSkewParameters:
    values = dict(parameter_set.parameters)
    return QuoteSkewParameters(
        bar_size_ms=int(parameter_set.bar_size),
        vwap_deviation_threshold=float(values["vwap_deviation_threshold"]),
        holding_horizon_bars=int(values["holding_horizon_bars"]),
        half_spread_bps=float(values["half_spread_bps"]),
        fee_bps=float(values["fee_bps"]),
        vwap_window_bars=int(values["vwap_window_bars"]),
    )


def _metrics(evaluation: ProxyEvaluation) -> dict[str, object]:
    active = evaluation.position != 0.0
    net = evaluation.net_return
    gross = evaluation.gross_return
    active_markout = evaluation.markout[active]
    return {
        "observations": int(net.size),
        "active_observations": int(active.sum()),
        "active_rate": float(active.mean()),
        "gross_return": {"sum": float(gross.sum()), "mean": float(gross.mean())},
        "net_return": {"sum": float(net.sum()), "mean": float(net.mean())},
        "markout": {
            "mean_active": None if not active_markout.size else float(active_markout.mean()),
            "median_active": None if not active_markout.size else float(np.median(active_markout)),
        },
        "cost": {"sum": float(evaluation.cost.sum()), "mean": float(evaluation.cost.mean())},
        "tail": {"net_q01": float(np.quantile(net, 0.01)), "net_q05": float(np.quantile(net, 0.05))},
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
        "tail": {"net_q01": 0.0, "net_q05": 0.0},
    }


def _combined_metrics(evaluations: list[ProxyEvaluation]) -> dict[str, object]:
    if not evaluations:
        raise ValueError("at least one OOS evaluation is required")
    return _metrics(
        ProxyEvaluation(
            event_time_ms=np.concatenate([item.event_time_ms for item in evaluations]),
            position=np.concatenate([item.position for item in evaluations]),
            gross_return=np.concatenate([item.gross_return for item in evaluations]),
            net_return=np.concatenate([item.net_return for item in evaluations]),
            markout=np.concatenate([item.markout for item in evaluations]),
            cost=np.concatenate([item.cost for item in evaluations]),
        )
    )


def _window_indices(bars: TimeBars, start_ms: int, stop_ms: int) -> tuple[int, int]:
    start = int(np.searchsorted(bars.start_time_ms, start_ms, side="left"))
    stop = int(np.searchsorted(bars.start_time_ms, stop_ms, side="left"))
    return start, stop


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _artifact_id(config: ExperimentConfig, sources: tuple[dict[str, str], ...], records: tuple[Trade, ...]) -> str:
    payload = {
        "config": asdict(config),
        "sources": sources,
        "symbol": records[0].symbol,
        "trade_count": len(records),
        "start_time_ms": records[0].event_time_ms,
        "end_time_ms": records[-1].event_time_ms,
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _rejected_payload(
    run_id: str,
    config: ExperimentConfig,
    records: tuple[Trade, ...],
    reference: str,
    sources: tuple[dict[str, str], ...],
    reasons: list[str],
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "kind": "research_evaluation_proxy",
        "verdict": "rejected",
        "reasons": reasons,
        "signal": {"id": _SIGNAL_ID, "description": "counterfactual profile/VWAP mean-reversion quote-skew proxy"},
        "baseline": {"id": _BASELINE_ID, "description": "zero signal and zero inventory"},
        "market": {"market_type": "um", "symbol": records[0].symbol},
        "data": {
            "trade_count": len(records),
            "start_time_ms": records[0].event_time_ms,
            "end_time_ms": records[-1].event_time_ms,
            "coverage_ms": records[-1].event_time_ms - records[0].event_time_ms,
        },
        "source_manifest": {"reference": reference, "sources": list(sources)},
        "configuration": asdict(config),
        "folds": [],
        "out_of_sample": None,
        "selected_parameter_ids": [],
    }

@dataclass(frozen=True, slots=True)
class _WalkForwardEvaluation:
    """The train-selected evaluations produced from one set of time bars."""

    folds: list[dict[str, object]]
    out_of_sample: list[ProxyEvaluation]
    selected_parameter_ids: list[str]
    selection_failures: list[str]
    fold_count: int
    split_error: str | None


def _evaluate_walk_forward(
    config: ExperimentConfig,
    bars_by_size: Mapping[int, TimeBars],
    *,
    market_id: str,
) -> _WalkForwardEvaluation:
    """Select on each train window and evaluate only its following OOS window."""
    master_bars = bars_by_size[min(config.bar_sizes_ms)]
    max_horizon = max(config.holding_horizons_bars)
    try:
        splits = generate_walk_forward_splits(
            master_bars.start_time_ms,
            WalkForwardConfig(
                mode="expanding",
                min_train_samples=config.min_train_bars,
                test_samples=config.test_bars,
                embargo_samples=0,
                lookahead_samples=max_horizon,
            ),
            market_id=market_id,
        )
    except ValueError as error:
        return _WalkForwardEvaluation([], [], [], [], 0, str(error))
    if len(splits) < config.min_folds:
        return _WalkForwardEvaluation([], [], [], [], len(splits), None)

    parameter_sets = _parameter_sets(config)
    fold_payloads: list[dict[str, object]] = []
    oos_evaluations: list[ProxyEvaluation] = []
    selected_ids: list[str] = []
    selection_failures: list[str] = []
    for split in splits:
        train_start_ms = int(master_bars.start_time_ms[split.train_indices[0]])
        train_stop_index = int(split.train_indices[-1]) + 1
        test_stop_index = int(split.test_indices[-1]) + 1
        train_stop_ms = (
            int(master_bars.start_time_ms[train_stop_index])
            if train_stop_index < master_bars.start_time_ms.size
            else int(master_bars.start_time_ms[-1]) + min(config.bar_sizes_ms)
        )
        test_start_ms = int(master_bars.start_time_ms[split.test_indices[0]])
        test_stop_ms = (
            int(master_bars.start_time_ms[test_stop_index])
            if test_stop_index < master_bars.start_time_ms.size
            else int(master_bars.start_time_ms[-1]) + min(config.bar_sizes_ms)
        )
        candidates: list[tuple[ParameterSet, ProxyEvaluation, TimeBars, tuple[int, int]]] = []
        for parameter_set in parameter_sets:
            parameters = _strategy_parameters(parameter_set)
            bars = bars_by_size[parameters.bar_size_ms]
            train_start, train_stop = _window_indices(bars, train_start_ms, train_stop_ms)
            try:
                train_evaluation = evaluate_quote_skew_proxy(
                    bars, parameters, start_index=train_start, stop_index=train_stop
                )
            except ValueError:
                continue
            test_start, test_stop = _window_indices(bars, test_start_ms, test_stop_ms)
            if test_stop - test_start <= parameters.holding_horizon_bars:
                continue
            candidates.append((parameter_set, train_evaluation, bars, (test_start, test_stop)))
        if not candidates:
            selection_failures.append(f"fold {split.fold} has no parameter with complete train and test markouts")
            continue

        def rank(candidate: tuple[ParameterSet, ProxyEvaluation, TimeBars, tuple[int, int]]) -> tuple[float, float, int, str]:
            metrics = _metrics(candidate[1])
            return (
                -float(metrics["net_return"]["mean"]),  # type: ignore[index]
                -float(metrics["tail"]["net_q05"]),  # type: ignore[index]
                -int(metrics["active_observations"]),
                candidate[0].parameter_id,
            )

        selected_set, train_evaluation, selected_bars, test_window = min(candidates, key=rank)
        parameters = _strategy_parameters(selected_set)
        oos_evaluation = evaluate_quote_skew_proxy(
            selected_bars, parameters, start_index=test_window[0], stop_index=test_window[1]
        )
        selected_ids.append(selected_set.parameter_id)
        oos_evaluations.append(oos_evaluation)
        fold_payloads.append(
            {
                "fold": split.fold,
                "train_window": {"start_time_ms": train_start_ms, "end_time_ms_exclusive": train_stop_ms},
                "test_window": {"start_time_ms": test_start_ms, "end_time_ms_exclusive": test_stop_ms},
                "selection": {
                    "scope": "train_only",
                    "parameter_id": selected_set.parameter_id,
                    "parameters": dict(selected_set.parameters),
                    "train_metrics": _metrics(train_evaluation),
                },
                "out_of_sample": {
                    "signal_metrics": _metrics(oos_evaluation),
                    "baseline_metrics": _baseline_metrics(oos_evaluation.net_return.size),
                },
            }
        )
    return _WalkForwardEvaluation(
        fold_payloads,
        oos_evaluations,
        selected_ids,
        selection_failures,
        len(splits),
        None,
    )


def run_experiment(
    trades: Iterable[Trade],
    *,
    source_manifest: str | Path | Mapping[str, object],
    output_directory: str | Path,
    config: ExperimentConfig = ExperimentConfig(),
) -> ExperimentRunResult:
    """Run a bounded train-selected, chronologically OOS proxy experiment.

    Parameter ranking uses only each fold's training bars.  Each returned OOS
    markout also terminates inside that fold's test bars, preventing both tuning
    and target leakage from a test fold.
    """

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    records = _records(trades)
    reference, sources = _source_manifest(source_manifest)
    source_hashes = {item["checksum_sha256"] for item in sources}
    if any(trade.source_sha256.lower() not in source_hashes for trade in records):
        raise ValueError("every normalized trade source_sha256 must appear in source_manifest")
    run_id = _artifact_id(config, sources, records)
    output_path = Path(output_directory) / f"{run_id}.json"

    coverage_ms = records[-1].event_time_ms - records[0].event_time_ms
    if coverage_ms < config.min_coverage_ms:
        reasons = [
            f"inadequate date coverage: {coverage_ms}ms is below required {config.min_coverage_ms}ms",
            "no parameter selection or OOS evaluation was performed",
        ]
        _persist(output_path, _rejected_payload(run_id, config, records, reference, sources, reasons))
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())

    bars_by_size: dict[int, TimeBars] = {}
    for bar_size in config.bar_sizes_ms:
        seed_parameters = QuoteSkewParameters(
            bar_size_ms=bar_size,
            vwap_deviation_threshold=config.vwap_deviation_thresholds[0],
            holding_horizon_bars=config.holding_horizons_bars[0],
            half_spread_bps=config.half_spread_bps[0],
            fee_bps=config.fee_bps[0],
            vwap_window_bars=config.vwap_window_bars,
        )
        bars_by_size[bar_size] = build_time_bars(records, seed_parameters)
    evaluation = _evaluate_walk_forward(config, bars_by_size, market_id=f"um:{records[0].symbol}")
    if evaluation.split_error is not None:
        reasons = [
            f"inadequate chronological folds: {evaluation.split_error}",
            "no parameter selection or OOS evaluation was performed",
        ]
        _persist(output_path, _rejected_payload(run_id, config, records, reference, sources, reasons))
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())
    if evaluation.fold_count < config.min_folds:
        reasons = [f"inadequate chronological folds: found {evaluation.fold_count}, require {config.min_folds}"]
        _persist(output_path, _rejected_payload(run_id, config, records, reference, sources, reasons))
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())
    if evaluation.selection_failures or len(evaluation.out_of_sample) < config.min_folds:
        reasons = evaluation.selection_failures or [
            f"only {len(evaluation.out_of_sample)} complete folds were evaluable"
        ]
        payload = _rejected_payload(run_id, config, records, reference, sources, reasons)
        payload["folds"] = evaluation.folds
        payload["selected_parameter_ids"] = evaluation.selected_parameter_ids
        _persist(output_path, payload)
        return ExperimentRunResult(
            run_id,
            output_path,
            "rejected",
            tuple(reasons),
            tuple(evaluation.selected_parameter_ids),
        )

    oos_metrics = _combined_metrics(evaluation.out_of_sample)
    reasons: list[str] = []
    active_observations = int(oos_metrics["active_observations"])
    mean_net_return = float(oos_metrics["net_return"]["mean"])  # type: ignore[index]
    lower_tail = float(oos_metrics["tail"]["net_q05"])  # type: ignore[index]
    if active_observations < config.min_oos_active_samples:
        reasons.append(f"OOS active observations {active_observations} below required {config.min_oos_active_samples}")
    if mean_net_return <= float(config.minimum_oos_mean_net_return):
        reasons.append("OOS mean net return did not exceed the predefined threshold")
    if lower_tail < float(config.minimum_oos_lower_tail):
        reasons.append("OOS net-return lower tail fell below the predefined threshold")
    verdict = "accepted" if not reasons else "rejected"
    payload: dict[str, object] = {
        "run_id": run_id,
        "kind": "research_evaluation_proxy",
        "verdict": verdict,
        "reasons": reasons,
        "signal": {"id": _SIGNAL_ID, "description": "counterfactual profile/VWAP mean-reversion quote-skew proxy"},
        "baseline": {"id": _BASELINE_ID, "description": "zero signal and zero inventory"},
        "market": {"market_type": "um", "symbol": records[0].symbol},
        "data": {
            "trade_count": len(records),
            "start_time_ms": records[0].event_time_ms,
            "end_time_ms": records[-1].event_time_ms,
            "coverage_ms": coverage_ms,
            "minimum_calendar_days": ceil(config.min_coverage_ms / _DAY_MS),
        },
        "source_manifest": {"reference": reference, "sources": list(sources)},
        "configuration": asdict(config),
        "folds": evaluation.folds,
        "out_of_sample": {
            "signal_metrics": oos_metrics,
            "baseline_metrics": _baseline_metrics(int(oos_metrics["observations"])),
        },
        "selected_parameter_ids": evaluation.selected_parameter_ids,
    }
    _persist(output_path, payload)
    return ExperimentRunResult(
        run_id, output_path, verdict, tuple(reasons), tuple(evaluation.selected_parameter_ids)
    )


def _source_manifest_hash(source_manifest: str | Path | Mapping[str, object]) -> str:
    """Hash the exact file, or canonical inline value, used for source lineage."""
    if isinstance(source_manifest, (str, Path)):
        try:
            payload = Path(source_manifest).read_bytes()
        except OSError as error:
            raise ValueError("source_manifest must reference readable JSON") from error
    elif isinstance(source_manifest, Mapping):
        try:
            payload = json.dumps(
                dict(source_manifest), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError("inline source_manifest must be JSON serializable") from error
    else:
        raise TypeError("source_manifest must be a JSON path or mapping")
    return sha256(payload).hexdigest()


def _time_bars_from_research_minutes(
    start_time_ms: np.ndarray,
    close: np.ndarray,
    minute_vwap: np.ndarray,
    volume: np.ndarray,
    *,
    bar_size_ms: int,
    vwap_window_bars: int,
) -> TimeBars:
    """Aggregate contiguous minute summaries without constructing trade records."""
    if bar_size_ms % 60_000:
        raise ValueError("research-bar experiments require bar_sizes_ms divisible by 60000")
    minutes_per_bar = bar_size_ms // 60_000
    bar_count = (start_time_ms.size + minutes_per_bar - 1) // minutes_per_bar
    group = np.arange(start_time_ms.size, dtype=np.int64) // minutes_per_bar
    base_volume = np.bincount(group, weights=volume, minlength=bar_count).astype(np.float64, copy=False)
    quote_volume = np.bincount(group, weights=minute_vwap * volume, minlength=bar_count).astype(
        np.float64, copy=False
    )
    squared_quote_volume = np.bincount(
        group, weights=minute_vwap * minute_vwap * volume, minlength=bar_count
    ).astype(np.float64, copy=False)
    last_indices = np.minimum(
        (np.arange(bar_count, dtype=np.int64) + 1) * minutes_per_bar - 1,
        start_time_ms.size - 1,
    )
    aggregated_close = close[last_indices]
    window = vwap_window_bars
    cumulative_base = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(base_volume)))
    cumulative_quote = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(quote_volume)))
    cumulative_square = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(squared_quote_volume)))
    starts = np.maximum(np.arange(bar_count, dtype=np.int64) + 1 - window, 0)
    trailing_base = cumulative_base[1:] - cumulative_base[starts]
    trailing_quote = cumulative_quote[1:] - cumulative_quote[starts]
    trailing_square = cumulative_square[1:] - cumulative_square[starts]
    vwap = np.divide(
        trailing_quote, trailing_base, out=aggregated_close.copy(), where=trailing_base > 0.0
    )
    second_moment = np.divide(
        trailing_square, trailing_base, out=vwap * vwap, where=trailing_base > 0.0
    )
    return TimeBars(
        start_time_ms=int(start_time_ms[0]) + np.arange(bar_count, dtype=np.int64) * bar_size_ms,
        close=aggregated_close,
        vwap=vwap,
        vwap_std=np.sqrt(np.maximum(second_moment - vwap * vwap, 0.0)),
        base_volume=base_volume,
    )


def _research_bar_artifact_payload(
    *,
    run_id: str,
    verdict: str,
    reasons: list[str],
    market: str,
    symbol: str,
    duckdb_path: Path,
    bar_reducer_run_id: str,
    raw_trade_count: int,
    bar_count: int,
    start_time_ms: int,
    end_time_ms_exclusive: int,
    config: ExperimentConfig,
    manifest_reference: str,
    manifest_hash: str,
    sources: tuple[dict[str, str], ...],
    folds: list[dict[str, object]],
    out_of_sample: Mapping[str, object] | None,
    selected_parameter_ids: list[str],
) -> dict[str, object]:
    """Build the auditable artifact shared by successful and rejected bar runs."""
    return {
        "run_id": run_id,
        "kind": "research_evaluation_proxy_duckdb_research_bars",
        "verdict": verdict,
        "reasons": reasons,
        "signal": {"id": _SIGNAL_ID, "description": "counterfactual profile/VWAP mean-reversion quote-skew proxy"},
        "baseline": {"id": _BASELINE_ID, "description": "zero signal and zero inventory"},
        "market": {"market_type": market, "symbol": symbol},
        "data": {
            "storage": "duckdb_research_bars",
            "duckdb_path": str(duckdb_path),
            "bar_reducer_run_id": bar_reducer_run_id,
            "raw_trade_count": raw_trade_count,
            "bar_count": bar_count,
            "start_time_ms": start_time_ms,
            "end_time_ms_exclusive": end_time_ms_exclusive,
            "coverage_ms": end_time_ms_exclusive - start_time_ms,
            "minute_interval_ms": 60_000,
            "minimum_calendar_days": ceil(config.min_coverage_ms / _DAY_MS),
        },
        "source_manifest": {
            "reference": manifest_reference,
            "sha256": manifest_hash,
            "sources": list(sources),
        },
        "configuration": asdict(config),
        "folds": folds,
        "out_of_sample": out_of_sample,
        "selected_parameter_ids": selected_parameter_ids,
    }


def run_research_bar_experiment(
    duckdb_path: str | Path,
    bar_reducer_run_id: str,
    *,
    source_manifest: str | Path | Mapping[str, object],
    output_directory: str | Path,
    config: ExperimentConfig = ExperimentConfig(),
) -> ExperimentRunResult:
    """Evaluate persisted USDⓈ-M research bars without loading raw trades.

    The DuckDB query returns only four dense NumPy columns for the ordered
    minute bars.  Each parameter is selected on its fold's train bars before
    the identical OOS evaluation and verdict controls used by
    :func:`run_experiment`.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if not isinstance(bar_reducer_run_id, str) or not bar_reducer_run_id.strip():
        raise ValueError("bar_reducer_run_id must be a non-empty string")
    database = Path(duckdb_path).resolve()
    reference, sources = _source_manifest(source_manifest)
    manifest_hash = _source_manifest_hash(source_manifest)
    source_hashes = {item["checksum_sha256"] for item in sources}

    try:
        connection = duckdb.connect(str(database), read_only=True)
    except duckdb.Error as error:
        raise ValueError("duckdb_path must reference a readable DuckDB database") from error
    try:
        run = connection.execute(
            """SELECT market_type, symbol, trade_count, bar_count
               FROM research_bar_runs WHERE run_id = ?""",
            [bar_reducer_run_id],
        ).fetchone()
        if run is None:
            raise ValueError("bar_reducer_run_id has no persisted research-bar run")
        market, symbol, raw_trade_count, expected_bar_count = run
        groups = connection.execute(
            """SELECT market_type, symbol, count(*)
               FROM research_bars WHERE run_id = ?
               GROUP BY market_type, symbol""",
            [bar_reducer_run_id],
        ).fetchall()
        if len(groups) != 1 or tuple(groups[0][:2]) != (market, symbol):
            raise ValueError("research bars must contain exactly one declared market and symbol")
        if market != MarketType.UM.value:
            raise ValueError("research-bar experiment accepts only USDⓈ-M bars")
        columns = connection.execute(
            """SELECT minute_start_time_ms, close, vwap, total_volume
               FROM research_bars
               WHERE run_id = ? AND market_type = ? AND symbol = ?
               ORDER BY minute_start_time_ms""",
            [bar_reducer_run_id, market, symbol],
        ).fetchnumpy()
        bar_source_rows = connection.execute(
            """SELECT DISTINCT source_sha256 FROM research_bars
               WHERE run_id = ? AND market_type = ? AND symbol = ?""",
            [bar_reducer_run_id, market, symbol],
        ).fetchall()
    except duckdb.Error as error:
        raise ValueError("research-bar tables are unavailable or unreadable") from error
    finally:
        connection.close()

    start_time_ms = np.asarray(columns["minute_start_time_ms"], dtype=np.int64)
    close = np.asarray(columns["close"], dtype=np.float64)
    minute_vwap = np.asarray(columns["vwap"], dtype=np.float64)
    volume = np.asarray(columns["total_volume"], dtype=np.float64)
    if not start_time_ms.size:
        raise ValueError("research-bar run has no bars")
    if start_time_ms.size != int(expected_bar_count):
        raise ValueError("research-bar count does not reconcile to its persisted run")
    if np.any(start_time_ms % 60_000) or np.any(start_time_ms[1:] - start_time_ms[:-1] != 60_000):
        raise ValueError("research bars are missing or noncontiguous at one-minute boundaries")
    if (
        not np.all(np.isfinite(close))
        or not np.all(np.isfinite(minute_vwap))
        or not np.all(np.isfinite(volume))
        or np.any(close <= 0.0)
        or np.any(minute_vwap <= 0.0)
        or np.any(volume <= 0.0)
    ):
        raise ValueError("research bars must have finite positive close, vwap, and volume")
    bar_source_hashes = {str(row[0]).lower() for row in bar_source_rows}
    if not bar_source_hashes or not bar_source_hashes <= source_hashes:
        raise ValueError("every research-bar source_sha256 must appear in source_manifest")

    end_time_ms_exclusive = int(start_time_ms[-1]) + 60_000
    coverage_ms = end_time_ms_exclusive - int(start_time_ms[0])
    identity = {
        "config": asdict(config),
        "duckdb_path": str(database),
        "bar_reducer_run_id": bar_reducer_run_id,
        "source_manifest_sha256": manifest_hash,
        "market": market,
        "symbol": symbol,
        "bar_count": int(start_time_ms.size),
        "start_time_ms": int(start_time_ms[0]),
        "end_time_ms_exclusive": end_time_ms_exclusive,
    }
    run_id = sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    output_path = Path(output_directory) / f"{run_id}.json"
    payload_arguments = {
        "run_id": run_id,
        "market": str(market),
        "symbol": str(symbol),
        "duckdb_path": database,
        "bar_reducer_run_id": bar_reducer_run_id,
        "raw_trade_count": int(raw_trade_count),
        "bar_count": int(start_time_ms.size),
        "start_time_ms": int(start_time_ms[0]),
        "end_time_ms_exclusive": end_time_ms_exclusive,
        "config": config,
        "manifest_reference": reference,
        "manifest_hash": manifest_hash,
        "sources": sources,
    }
    if coverage_ms < config.min_coverage_ms:
        reasons = [
            f"inadequate date coverage: {coverage_ms}ms is below required {config.min_coverage_ms}ms",
            "no parameter selection or OOS evaluation was performed",
        ]
        _persist(
            output_path,
            _research_bar_artifact_payload(
                **payload_arguments,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
            ),
        )
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())

    bars_by_size = {
        bar_size: _time_bars_from_research_minutes(
            start_time_ms,
            close,
            minute_vwap,
            volume,
            bar_size_ms=bar_size,
            vwap_window_bars=config.vwap_window_bars,
        )
        for bar_size in config.bar_sizes_ms
    }
    evaluation = _evaluate_walk_forward(config, bars_by_size, market_id=f"{market}:{symbol}")
    if evaluation.split_error is not None:
        reasons = [
            f"inadequate chronological folds: {evaluation.split_error}",
            "no parameter selection or OOS evaluation was performed",
        ]
        _persist(
            output_path,
            _research_bar_artifact_payload(
                **payload_arguments,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
            ),
        )
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())
    if evaluation.fold_count < config.min_folds:
        reasons = [f"inadequate chronological folds: found {evaluation.fold_count}, require {config.min_folds}"]
        _persist(
            output_path,
            _research_bar_artifact_payload(
                **payload_arguments,
                verdict="rejected",
                reasons=reasons,
                folds=[],
                out_of_sample=None,
                selected_parameter_ids=[],
            ),
        )
        return ExperimentRunResult(run_id, output_path, "rejected", tuple(reasons), ())
    if evaluation.selection_failures or len(evaluation.out_of_sample) < config.min_folds:
        reasons = evaluation.selection_failures or [
            f"only {len(evaluation.out_of_sample)} complete folds were evaluable"
        ]
        _persist(
            output_path,
            _research_bar_artifact_payload(
                **payload_arguments,
                verdict="rejected",
                reasons=reasons,
                folds=evaluation.folds,
                out_of_sample=None,
                selected_parameter_ids=evaluation.selected_parameter_ids,
            ),
        )
        return ExperimentRunResult(
            run_id, output_path, "rejected", tuple(reasons), tuple(evaluation.selected_parameter_ids)
        )

    oos_metrics = _combined_metrics(evaluation.out_of_sample)
    reasons: list[str] = []
    active_observations = int(oos_metrics["active_observations"])
    if active_observations < config.min_oos_active_samples:
        reasons.append(f"OOS active observations {active_observations} below required {config.min_oos_active_samples}")
    if float(oos_metrics["net_return"]["mean"]) <= float(config.minimum_oos_mean_net_return):  # type: ignore[index]
        reasons.append("OOS mean net return did not exceed the predefined threshold")
    if float(oos_metrics["tail"]["net_q05"]) < float(config.minimum_oos_lower_tail):  # type: ignore[index]
        reasons.append("OOS net-return lower tail fell below the predefined threshold")
    verdict = "accepted" if not reasons else "rejected"
    _persist(
        output_path,
        _research_bar_artifact_payload(
            **payload_arguments,
            verdict=verdict,
            reasons=reasons,
            folds=evaluation.folds,
            out_of_sample={
                "signal_metrics": oos_metrics,
                "baseline_metrics": _baseline_metrics(int(oos_metrics["observations"])),
            },
            selected_parameter_ids=evaluation.selected_parameter_ids,
        ),
    )
    return ExperimentRunResult(
        run_id, output_path, verdict, tuple(reasons), tuple(evaluation.selected_parameter_ids)
    )


__all__ = ["ExperimentConfig", "ExperimentRunResult", "run_experiment", "run_research_bar_experiment"]
