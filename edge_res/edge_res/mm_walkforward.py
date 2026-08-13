"""Chronological tuning for the aggregate-trade MM proxy; never live execution."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Final, Literal

import polars as pl

from .mm_metrics import IntervalMark, LedgerFill, SimulationProvenance, analyze_ledger
from .mm_sim import LIMITATIONS, MmSimulationConfig, MmSimulationResult, simulate_mm
from .mm_strategies import MmStrategyConfig, baseline_decisions, hvn_lvn_decisions
from .um_profile_signals import build_um_hvn_lvn_location

StrategyName = Literal["baseline", "hvn_lvn"]
_RESULT_LABEL: Final = "simulated trade-through proxy result; not real PnL"
_PROXY_LIMITATIONS: Final = (
    "Aggregate-trade trade-through proxy; inferred fills are not observed maker fills.",
    "No historical BBO, queue position, latency, order-book depth, or real fill probability is available.",
    "Selection uses chronological training and validation proxy net PnL only; the test period is untouched during selection.",
    "Results are simulated proxy results, not real fill or live PnL estimates.",
)


def _nonempty_limitations(*sources: object) -> tuple[str, ...]:
    """Return trimmed limitation text without treating a scalar string as characters."""
    normalized: list[str] = []
    for source in sources:
        if isinstance(source, str):
            candidates = (source,)
        elif isinstance(source, tuple):
            candidates = source
        else:
            continue
        for limitation in candidates:
            if isinstance(limitation, str) and (text := limitation.strip()):
                normalized.append(text)
    return tuple(normalized)




@dataclass(frozen=True, slots=True)
class WalkForwardTuningConfig:
    """Grid and contiguous chronological fold definition."""
    base_offsets: tuple[float, ...] = (0.0005, 0.001)
    inventory_skews: tuple[float, ...] = (0.0,)
    hvn_lvn_spread_multipliers: tuple[float, ...] = (1.0, 1.5)
    strategies: tuple[StrategyName, ...] = ("baseline", "hvn_lvn")
    train_blocks: int = 3
    validation_blocks: int = 1
    test_blocks: int = 1
    min_decisions_per_block: int = 2
    max_drawdown: float | None = None
    max_abs_inventory: float | None = None
    simulation: MmSimulationConfig = field(default_factory=lambda: MmSimulationConfig(
        maker_fee_rate=0.0002, terminal_taker_cost_rate=0.0005, max_inventory=1.0
    ))
    source_tape: str = "classified_trades.parquet"

    def __post_init__(self) -> None:
        for name, values, positive in (
            ("base_offsets", self.base_offsets, True),
            ("inventory_skews", self.inventory_skews, False),
            ("hvn_lvn_spread_multipliers", self.hvn_lvn_spread_multipliers, True),
        ):
            if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or (v <= 0 if positive else v < 0) for v in values):
                raise ValueError(f"{name} must contain {'positive' if positive else 'non-negative'} finite numbers")
        if not self.strategies or any(s not in ("baseline", "hvn_lvn") for s in self.strategies) or len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be unique baseline and/or hvn_lvn values")
        if any(skew > base for skew in self.inventory_skews for base in self.base_offsets):
            raise ValueError("inventory_skews must not exceed any base_offset")
        if any(base * multiplier >= 1.0 for base in self.base_offsets for multiplier in self.hvn_lvn_spread_multipliers):
            raise ValueError("base_offsets multiplied by hvn_lvn_spread_multipliers must be below 1")
        for name in ("train_blocks", "validation_blocks", "test_blocks", "min_decisions_per_block"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_drawdown", "max_abs_inventory"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be non-negative or None")
        if not isinstance(self.simulation, MmSimulationConfig):
            raise TypeError("simulation must be an MmSimulationConfig")
        if not isinstance(self.source_tape, str) or not self.source_tape.strip():
            raise ValueError("source_tape must be non-empty")


MmWalkForwardConfig = WalkForwardTuningConfig


def run_walk_forward(trades: pl.DataFrame, signals: pl.DataFrame | None = None, *, config: WalkForwardTuningConfig | None = None) -> dict[str, object]:
    """Select a grid candidate on train/validation before running its test fold."""
    tuning = config or WalkForwardTuningConfig()
    if not isinstance(trades, pl.DataFrame):
        raise TypeError("trades must be a polars.DataFrame")
    if "hvn_lvn" in tuning.strategies and signals is None:
        raise ValueError("signals are required when tuning the hvn_lvn strategy")
    if signals is not None and not isinstance(signals, pl.DataFrame):
        raise TypeError("signals must be a polars.DataFrame or None")
    baseline = baseline_decisions(trades, _strategy_config(tuning.base_offsets[0], tuning.inventory_skews[0], 1.0))
    folds = _folds(baseline, tuning)
    candidates = _candidates(tuning)
    records: list[dict[str, object]] = []
    for candidate in candidates:
        decisions = _decisions(trades, signals, candidate)
        record = {"config_id": candidate["config_id"], "strategy": candidate["strategy"], "parameters": candidate["parameters"],
                  "training": _period(trades, decisions, folds["training"], tuning, candidate, "training"),
                  "validation": _period(trades, decisions, folds["validation"], tuning, candidate, "validation")}
        record["selection"] = _selection_status(record, tuning)
        records.append(record)
    eligible = [r for r in records if r["selection"]["eligible"]]
    if not eligible:
        raise ValueError("no configuration satisfies training/validation drawdown and inventory constraints")
    selected = min(eligible, key=_selection_key)
    # Test results are deliberately produced after (and cannot alter) selection.
    for candidate, record in zip(candidates, records):
        record["test"] = _period(trades, _decisions(trades, signals, candidate), folds["test"], tuning, candidate, "test")
    return {"schema_version": 1, "result_label": _RESULT_LABEL, "is_real_pnl": False, "proxy_limitations": list(_nonempty_limitations(_PROXY_LIMITATIONS)),
            "tuning_config": _tuning_json(tuning),
            "folds": {name: _fold_json(values) for name, values in folds.items()},
            "selection": {"criterion": "highest validation simulated proxy net PnL subject to training and validation drawdown/inventory constraints; training net PnL then config_id break ties", "test_data_used_for_selection": False,
                          "selected_config_id": selected["config_id"], "selected_strategy": selected["strategy"], "selected_parameters": selected["parameters"],
                          "selected_validation_proxy_net_pnl": selected["validation"]["simulation_summary"]["net_pnl"], "selection_rationale": selected["selection"]["rationale"]},
            "configurations": records}


walk_forward_grid_search = run_walk_forward


def _strategy_config(base: float, skew: float, multiplier: float) -> MmStrategyConfig:
    return MmStrategyConfig(base_offset=float(base), inventory_skew=float(skew), max_extra_spread=float(base) * (float(multiplier) - 1.0))


def _candidates(tuning: WalkForwardTuningConfig) -> list[dict[str, object]]:
    result = []
    for strategy in tuning.strategies:
        multipliers = (1.0,) if strategy == "baseline" else tuple(sorted(set(map(float, tuning.hvn_lvn_spread_multipliers))))
        for base in sorted(set(map(float, tuning.base_offsets))):
            for skew in sorted(set(map(float, tuning.inventory_skews))):
                for multiplier in multipliers:
                    result.append({"config_id": f"{strategy}|offset={base:.12g}|skew={skew:.12g}|spread_multiplier={multiplier:.12g}", "strategy": strategy,
                                   "parameters": {"base_offset": base, "inventory_skew": skew, "hvn_lvn_spread_multiplier": multiplier, "max_extra_spread": base * (multiplier - 1.0)}})
    return result


def _decisions(trades: pl.DataFrame, signals: pl.DataFrame | None, candidate: dict[str, object]) -> pl.DataFrame:
    params = candidate["parameters"]
    assert isinstance(params, dict)
    strategy = _strategy_config(float(params["base_offset"]), float(params["inventory_skew"]), float(params["hvn_lvn_spread_multiplier"]))
    if candidate["strategy"] == "baseline":
        return baseline_decisions(trades, strategy)
    assert signals is not None
    return hvn_lvn_decisions(trades, signals, strategy)


def _folds(decisions: pl.DataFrame, tuning: WalkForwardTuningConfig) -> dict[str, list[datetime]]:
    if not isinstance(decisions, pl.DataFrame) or not {"symbol", "ts"}.issubset(decisions.columns):
        raise ValueError("baseline strategy did not return symbol and ts decisions")
    timestamps = decisions.get_column("ts").to_list()
    if not timestamps or any(not isinstance(v, datetime) for v in timestamps) or timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("baseline strategy must return unique sorted timestamped decisions")
    count = tuning.train_blocks + tuning.validation_blocks + tuning.test_blocks
    if len(timestamps) < count * tuning.min_decisions_per_block:
        raise ValueError(f"insufficient history: need at least {count * tuning.min_decisions_per_block} decisions for {count} chronological blocks")
    size, extra = divmod(len(timestamps), count)
    chunks, cursor = [], 0
    for index in range(count):
        chunk_size = size + (index < extra)
        chunks.append(timestamps[cursor:cursor + chunk_size]); cursor += chunk_size
    train_end, validation_end = tuning.train_blocks, tuning.train_blocks + tuning.validation_blocks
    return {"training": [v for c in chunks[:train_end] for v in c], "validation": [v for c in chunks[train_end:validation_end] for v in c], "test": [v for c in chunks[validation_end:] for v in c]}


def _period(trades: pl.DataFrame, decisions: pl.DataFrame, timestamps: list[datetime], tuning: WalkForwardTuningConfig, candidate: dict[str, object], period: str) -> dict[str, object]:
    subset = decisions.filter(pl.col("ts").is_in(timestamps))
    if subset.is_empty():
        return {"status": "insufficient_decisions", "decision_count": 0, "simulation_summary": None, "ledger_metrics": None, "maximum_absolute_inventory": None}
    simulation = simulate_mm(trades.filter(pl.col("ts") < timestamps[-1] + timedelta(minutes=1)), subset, tuning.simulation)
    return {"status": "ok", "decision_count": subset.height, "simulation_summary": _native(simulation.summary),
            "ledger_metrics": _metrics(simulation, candidate, period, tuning.source_tape), "maximum_absolute_inventory": max(abs(float(v)) for v in simulation.ledger.get_column("inventory_after_fills").to_list())}


def _metrics(simulation: MmSimulationResult, candidate: dict[str, object], period: str, source_tape: str) -> dict[str, object]:
    fills, marks = [], []
    for row in simulation.ledger.iter_rows(named=True):
        interval = _stamp(row["ts"])
        if row["fair_price"] is not None:
            marks.append(IntervalMark(interval, float(row["fair_price"])))
        if row["bid_filled"]:
            fills.append(LedgerFill(interval, "buy", float(row["bid_fill_price"]), float(row["bid_fill_quantity"]), float(row["bid_maker_fee"])))
        if row["ask_filled"]:
            fills.append(LedgerFill(interval, "sell", float(row["ask_fill_price"]), float(row["ask_fill_quantity"]), float(row["ask_maker_fee"])))
    summary = simulation.summary
    provenance = SimulationProvenance(strategy_id=str(candidate["strategy"]), config_id=str(candidate["config_id"]), run_id=f"{period}:{candidate['config_id']}", symbol=str(summary["symbol"]), source_tape=source_tape, limitations=_nonempty_limitations(LIMITATIONS, _PROXY_LIMITATIONS))
    return analyze_ledger(provenance, fills, marks, terminal_mark=float(summary["terminal_mark_price"]), terminal_close_penalty=float(summary["terminal_taker_cost"])).to_dict()


def _selection_status(record: dict[str, object], tuning: WalkForwardTuningConfig) -> dict[str, object]:
    training, validation = record["training"], record["validation"]
    assert isinstance(training, dict) and isinstance(validation, dict)
    if training["status"] != "ok" or validation["status"] != "ok":
        return {"eligible": False, "rationale": "rejected: candidate did not emit decisions in every selection period"}
    inventory_limit = float(tuning.max_abs_inventory if tuning.max_abs_inventory is not None else tuning.simulation.max_inventory)
    failures = []
    for name, result in (("training", training), ("validation", validation)):
        metrics = result["ledger_metrics"]
        assert isinstance(metrics, dict)
        drawdown = float(metrics["metrics"]["drawdown"]["maximum"])
        if tuning.max_drawdown is not None and drawdown > tuning.max_drawdown:
            failures.append(f"{name} drawdown {drawdown:.12g} exceeds {tuning.max_drawdown:.12g}")
        if float(result["maximum_absolute_inventory"]) > inventory_limit:
            failures.append(f"{name} absolute inventory exceeds {inventory_limit:.12g}")
    if failures:
        return {"eligible": False, "rationale": "rejected: " + "; ".join(failures)}
    return {"eligible": True, "rationale": f"eligible: validation simulated proxy net PnL {float(validation['simulation_summary']['net_pnl']):.12g} met all selection constraints"}


def _selection_key(record: dict[str, object]) -> tuple[float, float, str]:
    validation, training = record["validation"], record["training"]
    assert isinstance(validation, dict) and isinstance(training, dict)
    return (-float(validation["simulation_summary"]["net_pnl"]), -float(training["simulation_summary"]["net_pnl"]), str(record["config_id"]))


def _stamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _fold_json(values: list[datetime]) -> dict[str, object]:
    return {"decision_count": len(values), "start": _stamp(values[0]), "end": _stamp(values[-1])}


def _native(value: object) -> object:
    if isinstance(value, datetime): return _stamp(value)
    if isinstance(value, dict): return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_native(v) for v in value]
    return value


def _tuning_json(tuning: WalkForwardTuningConfig) -> dict[str, object]:
    """Serialize every pre-test grid and simulator assumption for replay."""
    return {
        "base_offsets": list(tuning.base_offsets),
        "inventory_skews": list(tuning.inventory_skews),
        "hvn_lvn_spread_multipliers": list(tuning.hvn_lvn_spread_multipliers),
        "strategies": list(tuning.strategies),
        "train_blocks": tuning.train_blocks,
        "validation_blocks": tuning.validation_blocks,
        "test_blocks": tuning.test_blocks,
        "min_decisions_per_block": tuning.min_decisions_per_block,
        "max_drawdown": tuning.max_drawdown,
        "max_abs_inventory": tuning.max_abs_inventory,
        "simulation": {
            "maker_fee_rate": tuning.simulation.maker_fee_rate,
            "terminal_taker_cost_rate": tuning.simulation.terminal_taker_cost_rate,
            "max_inventory": tuning.simulation.max_inventory,
            "quote_size": tuning.simulation.quote_size,
        },
        "source_tape": tuning.source_tape,
    }


FrameLoader = Callable[[Path], pl.DataFrame]
SignalBuilder = Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame]
_CLASSIFIED_TRADES_FILE: Final = "classified_trades.parquet"
_PROFILE_HISTOGRAM_FILE: Final = "profile_histogram.parquet"


def load_materialized_walk_forward_inputs(
    run_path: str | Path,
    *,
    classified_trades_loader: FrameLoader = pl.read_parquet,
    profile_histogram_loader: FrameLoader = pl.read_parquet,
    signal_builder: SignalBuilder = build_um_hvn_lvn_location,
) -> tuple[pl.DataFrame, pl.DataFrame, Path, Path]:
    """Load materialized sources and derive leakage-safe HVN/LVN signals."""
    root = Path(run_path)
    trades_path = root / _CLASSIFIED_TRADES_FILE
    profile_path = root / _PROFILE_HISTOGRAM_FILE
    missing = [str(path) for path in (trades_path, profile_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("materialized run lacks required files: " + ", ".join(missing))
    trades = classified_trades_loader(trades_path)
    profiles = profile_histogram_loader(profile_path)
    if not isinstance(trades, pl.DataFrame) or not isinstance(profiles, pl.DataFrame):
        raise TypeError("materialized loaders must return polars DataFrames")
    signals = signal_builder(profiles, trades)
    if not isinstance(signals, pl.DataFrame):
        raise TypeError("signal_builder must return a polars DataFrame")
    return trades.sort("ts"), signals.sort(["symbol", "ts"]), trades_path, profile_path


def run_materialized_walk_forward(
    run_path: str | Path,
    *,
    config: WalkForwardTuningConfig | None = None,
    classified_trades_loader: FrameLoader = pl.read_parquet,
    profile_histogram_loader: FrameLoader = pl.read_parquet,
    signal_builder: SignalBuilder = build_um_hvn_lvn_location,
) -> dict[str, object]:
    """Run the pre-test grid against one materialized classified-trade run."""
    trades, signals, trades_path, profile_path = load_materialized_walk_forward_inputs(
        run_path,
        classified_trades_loader=classified_trades_loader,
        profile_histogram_loader=profile_histogram_loader,
        signal_builder=signal_builder,
    )
    tuning = config or WalkForwardTuningConfig(source_tape=str(trades_path))
    report = run_walk_forward(trades, signals, config=tuning)
    report["materialized_inputs"] = {
        "run_path": str(Path(run_path)),
        "classified_trades": str(trades_path),
        "profile_histogram": str(profile_path),
        "hvn_lvn_signal_rows": signals.height,
    }
    return report


def write_walk_forward_report(report: dict[str, object], output: str | Path) -> None:
    """Persist a JSON-native proxy report without claiming executable PnL."""
    with Path(output).open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _grid_values(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a comma-separated numeric grid: {value!r}") from exc
    if not values or any(not isfinite(item) for item in values):
        raise argparse.ArgumentTypeError("grid values must be finite numbers")
    return values


def _flatten_grid(values: Sequence[tuple[float, ...]] | None, default: tuple[float, ...]) -> tuple[float, ...]:
    return default if values is None else tuple(item for group in values for item in group)


def _parser() -> argparse.ArgumentParser:
    defaults = WalkForwardTuningConfig()
    parser = argparse.ArgumentParser(description="Run a walk-forward aggregate-trade trade-through proxy; never live execution.")
    parser.add_argument("--run", required=True, metavar="PATH", help="Materialized UM run directory containing classified trades and profile histogram")
    parser.add_argument("--output", required=True, metavar="FILE", help="Destination JSON proxy-simulation report")
    parser.add_argument("--base-offset", "--base-offsets", dest="base_offsets", action="append", type=_grid_values, metavar="GRID", help=f"Comma-separated base-offset grid (default: {','.join(map(str, defaults.base_offsets))})")
    parser.add_argument("--inventory-skew", "--inventory-skews", dest="inventory_skews", action="append", type=_grid_values, metavar="GRID", help=f"Comma-separated non-negative inventory-skew grid (default: {','.join(map(str, defaults.inventory_skews))})")
    parser.add_argument("--hvn-lvn-spread-multiplier", "--hvn-lvn-spread-multipliers", dest="hvn_lvn_spread_multipliers", action="append", type=_grid_values, metavar="GRID", help=f"Comma-separated HVN/LVN spread multiplier grid (default: {','.join(map(str, defaults.hvn_lvn_spread_multipliers))})")
    parser.add_argument("--strategy", dest="strategies", action="append", choices=("baseline", "hvn_lvn"), help="Strategy to include; repeat to override the default baseline/HVN-LVN grid")
    parser.add_argument("--train-blocks", type=int, default=defaults.train_blocks)
    parser.add_argument("--validation-blocks", type=int, default=defaults.validation_blocks)
    parser.add_argument("--test-blocks", type=int, default=defaults.test_blocks)
    parser.add_argument("--min-decisions-per-block", type=int, default=defaults.min_decisions_per_block)
    parser.add_argument("--max-drawdown", type=float, default=defaults.max_drawdown)
    parser.add_argument("--max-abs-inventory", type=float, default=defaults.max_abs_inventory)
    parser.add_argument("--maker-fee-rate", type=float, default=defaults.simulation.maker_fee_rate)
    parser.add_argument("--terminal-taker-cost-rate", type=float, default=defaults.simulation.terminal_taker_cost_rate)
    parser.add_argument("--max-inventory", type=float, default=defaults.simulation.max_inventory)
    parser.add_argument("--quote-size", type=float, default=defaults.simulation.quote_size)
    return parser


def _config_from_args(args: argparse.Namespace, source_tape: str) -> WalkForwardTuningConfig:
    defaults = WalkForwardTuningConfig()
    return WalkForwardTuningConfig(
        base_offsets=_flatten_grid(args.base_offsets, defaults.base_offsets),
        inventory_skews=_flatten_grid(args.inventory_skews, defaults.inventory_skews),
        hvn_lvn_spread_multipliers=_flatten_grid(args.hvn_lvn_spread_multipliers, defaults.hvn_lvn_spread_multipliers),
        strategies=tuple(args.strategies) if args.strategies is not None else defaults.strategies,
        train_blocks=args.train_blocks,
        validation_blocks=args.validation_blocks,
        test_blocks=args.test_blocks,
        min_decisions_per_block=args.min_decisions_per_block,
        max_drawdown=args.max_drawdown,
        max_abs_inventory=args.max_abs_inventory,
        simulation=MmSimulationConfig(
            maker_fee_rate=args.maker_fee_rate,
            terminal_taker_cost_rate=args.terminal_taker_cost_rate,
            max_inventory=args.max_inventory,
            quote_size=args.quote_size,
        ),
        source_tape=source_tape,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    classified_trades_loader: FrameLoader = pl.read_parquet,
    profile_histogram_loader: FrameLoader = pl.read_parquet,
    signal_builder: SignalBuilder = build_um_hvn_lvn_location,
) -> int:
    """Persist a reproducible materialized-run trade-through proxy report."""
    try:
        args = _parser().parse_args(argv)
        source_tape = str(Path(args.run) / _CLASSIFIED_TRADES_FILE)
        report = run_materialized_walk_forward(
            args.run,
            config=_config_from_args(args, source_tape),
            classified_trades_loader=classified_trades_loader,
            profile_histogram_loader=profile_histogram_loader,
            signal_builder=signal_builder,
        )
        write_walk_forward_report(report, args.output)
    except Exception as exc:
        print(f"error: walk-forward proxy simulation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, separators=(",", ":"), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MmWalkForwardConfig", "WalkForwardTuningConfig", "load_materialized_walk_forward_inputs", "main", "run_materialized_walk_forward", "run_walk_forward", "walk_forward_grid_search", "write_walk_forward_report"]
