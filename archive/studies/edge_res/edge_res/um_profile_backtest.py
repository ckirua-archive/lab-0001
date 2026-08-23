"""Evidence-gated backtest for the executable UM profile hypotheses.

This module intentionally evaluates only trade-derived profile/flow features. It
never treats relative depth as a quote and records hypotheses without BBO or
liquidation coverage as unavailable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean, median
from typing import Final

import polars as pl

from .um_evidence import UmEvidenceConfig, analyze_um_depth_evidence
from .um_profile_signals import (
    build_um_cumulative_delta_divergence,
    build_um_hvn_lvn_location,
    build_um_value_area_width_regime,
)

UTC: Final = timezone.utc
_MINUTE: Final = timedelta(minutes=1)
_RV_HORIZON_MINUTES: Final = 15
_REQUIRED_TABLES: Final = frozenset({"normalized_trades", "classified_trades", "profile_histogram", "session_metrics", "footprint_levels"})


def _instant(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _target_schema() -> dict[str, pl.DataType]:
    return {"symbol": pl.String, "ts": pl.Datetime("us", time_zone="UTC"), "target": pl.Float64}


def _empty_target() -> pl.DataFrame:
    return pl.DataFrame(schema=_target_schema())


def _minute_closes(trades: pl.DataFrame) -> dict[tuple[str, datetime], float]:
    """Return the unique last valid trade price in each preceding minute."""
    required = {"symbol", "ts", "price"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"normalized_trades is missing columns: {', '.join(sorted(missing))}")
    buckets: dict[tuple[str, datetime], list[tuple[datetime, float]]] = {}
    for symbol, ts, raw_price in trades.select("symbol", "ts", "price").iter_rows():
        price = _finite(raw_price)
        if not isinstance(symbol, str) or not symbol or not isinstance(ts, datetime) or price is None or price <= 0:
            continue
        buckets.setdefault((symbol, ts.replace(second=0, microsecond=0) + _MINUTE), []).append((ts, price))
    closes: dict[tuple[str, datetime], float] = {}
    for key, values in buckets.items():
        latest = max(timestamp for timestamp, _ in values)
        prices = [price for timestamp, price in values if timestamp == latest]
        if len(prices) == 1:
            closes[key] = prices[0]
    return closes


def _forward_rv900(trades: pl.DataFrame, decisions: pl.DataFrame) -> pl.DataFrame:
    """Build the pre-registered 15-minute RV target using complete minute closes."""
    closes = _minute_closes(trades)
    rows: list[dict[str, object]] = []
    for symbol, ts in decisions.select("symbol", "ts").unique().iter_rows():
        prices = [closes.get((symbol, ts + _MINUTE * offset)) for offset in range(_RV_HORIZON_MINUTES + 1)]
        if any(price is None for price in prices):
            continue
        values = [float(price) for price in prices if price is not None]
        value = math.sqrt(sum(math.log(right / left) ** 2 for left, right in zip(values, values[1:])))
        if math.isfinite(value):
            rows.append({"symbol": symbol, "ts": ts, "target": value})
    return _empty_target() if not rows else pl.DataFrame(rows, schema=_target_schema()).sort(["symbol", "ts"])


def _forward_i60(classified: pl.DataFrame, decisions: pl.DataFrame) -> pl.DataFrame:
    """Build the pre-registered next-minute classified-trade imbalance target."""
    required = {"symbol", "ts", "quantity", "aggressor_side"}
    missing = required.difference(classified.columns)
    if missing:
        raise ValueError(f"classified_trades is missing columns: {', '.join(sorted(missing))}")
    volumes: dict[tuple[str, datetime], list[float]] = {}
    for symbol, ts, quantity, side in classified.select("symbol", "ts", "quantity", "aggressor_side").iter_rows():
        amount = _finite(quantity)
        if not isinstance(symbol, str) or not symbol or not isinstance(ts, datetime) or amount is None or amount < 0:
            continue
        bucket = volumes.setdefault((symbol, ts.replace(second=0, microsecond=0) + _MINUTE), [0.0, 0.0])
        if side == "buy":
            bucket[0] += amount
        elif side == "sell":
            bucket[1] += amount
    rows: list[dict[str, object]] = []
    for symbol, ts in decisions.select("symbol", "ts").unique().iter_rows():
        buy_sell = volumes.get((symbol, ts + _MINUTE))
        if buy_sell is None or buy_sell[0] + buy_sell[1] <= 0:
            continue
        rows.append({"symbol": symbol, "ts": ts, "target": (buy_sell[0] - buy_sell[1]) / sum(buy_sell)})
    return _empty_target() if not rows else pl.DataFrame(rows, schema=_target_schema()).sort(["symbol", "ts"])


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {"count": len(values), "mean": fmean(values), "median": median(values), "minimum": min(values), "maximum": max(values)}


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _conditional_distributions(joined: pl.DataFrame) -> dict[str, object]:
    complete = joined.drop_nulls(["signal", "target"]).filter(pl.col("signal").is_finite() & pl.col("target").is_finite())
    if complete.is_empty():
        empty = _distribution([])
        return {"all": empty, "lower_decile": empty, "upper_decile": empty, "cut_points": {"lower": None, "upper": None}}
    pairs = [(float(signal), float(target)) for signal, target in complete.select("signal", "target").iter_rows()]
    signals = [signal for signal, _ in pairs]
    lower, upper = _quantile(signals, 0.1), _quantile(signals, 0.9)
    return {"all": _distribution([target for _, target in pairs]), "lower_decile": _distribution([target for signal, target in pairs if signal <= lower]), "upper_decile": _distribution([target for signal, target in pairs if signal >= upper]), "cut_points": {"lower": lower, "upper": upper}}


def _evidence_dict(evidence: object) -> dict[str, object]:
    coverage = evidence.coverage
    promotion = evidence.promotion_evidence
    return {"observed_contrast": evidence.observed_contrast, "null_contrast": evidence.null_contrast, "control_contrast": evidence.control_contrast, "bootstrap_interval": None if evidence.bootstrap_interval is None else {"lower": evidence.bootstrap_interval[0], "upper": evidence.bootstrap_interval[1]}, "promotion_evidence": None if promotion is None else {"controlled_interval_excludes_zero": promotion.controlled_interval_excludes_zero, "null_contrast": promotion.null_contrast, "control_contrast": promotion.control_contrast}, "coverage": {"input_rows": coverage.input_rows, "complete_rows": coverage.complete_rows, "dropped_rows": coverage.dropped_rows, "distinct_timestamps": coverage.distinct_timestamps}}


def _evaluate(name: str, features: pl.DataFrame, targets: pl.DataFrame, target_name: str, config: UmEvidenceConfig) -> dict[str, object]:
    joined = features.select("symbol", "ts", "signal").join(targets, on=["symbol", "ts"], how="left")
    evidence = analyze_um_depth_evidence(joined, config=config)
    folds = [{"fold": fold.fold, "train_start": _instant(fold.train_start), "train_end": _instant(fold.train_end), "test_start": _instant(fold.test_start), "test_end": _instant(fold.test_end), "test_rows": fold.test_rows, "top_count": fold.top_count, "bottom_count": fold.bottom_count, "observed_contrast": fold.observed_contrast, "null_contrast": fold.null_contrast, "control_contrast": fold.control_contrast} for fold in evidence.fold_contrasts]
    return {"name": name, "availability": "available", "disposition": evidence.disposition, "reason": evidence.reason, "target": target_name, "coverage": {"feature_rows": features.height, "target_rows": targets.height, "joined_rows": joined.height, "complete_rows": evidence.coverage.complete_rows}, "conditional_distributions": _conditional_distributions(joined), "fold_metrics": folds, "evidence": _evidence_dict(evidence), "computational_cost": {"feature_rows": features.height, "target_rows": targets.height, "joined_rows": joined.height}}


def _unavailable(name: str, reason: str) -> dict[str, object]:
    empty = _distribution([])
    return {"name": name, "availability": "unavailable", "disposition": "unavailable", "reason": reason, "coverage": {"feature_rows": 0, "target_rows": 0, "joined_rows": 0, "complete_rows": 0}, "conditional_distributions": {"all": empty, "lower_decile": empty, "upper_decile": empty, "cut_points": {"lower": None, "upper": None}}, "fold_metrics": [], "evidence": None, "computational_cost": {"feature_rows": 0, "target_rows": 0, "joined_rows": 0}}


def _load_tables(run_path: str | Path) -> dict[str, pl.DataFrame]:
    root = Path(run_path)
    missing = [name for name in _REQUIRED_TABLES if not (root / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"materialized run lacks required tables: {', '.join(sorted(missing))}")
    return {name: pl.read_parquet(root / f"{name}.parquet") for name in _REQUIRED_TABLES}


def run_um_profile_backtest(run_path: str | Path | None = None, *, tables: Mapping[str, pl.DataFrame] | None = None, evidence_config: UmEvidenceConfig = UmEvidenceConfig()) -> dict[str, object]:
    """Evaluate all executable profile signals from one materialized UM run.

    ``tables`` is an injection seam for tests. Every feature-to-target join is
    explicitly on both ``symbol`` and ``ts``; no target crosses a symbol boundary.
    """
    if (run_path is None) == (tables is None):
        raise ValueError("provide exactly one of run_path or tables")
    source = _load_tables(run_path) if tables is None else dict(tables)
    missing = _REQUIRED_TABLES.difference(source)
    if missing:
        raise ValueError(f"tables lacks required materialized frames: {', '.join(sorted(missing))}")
    if not all(isinstance(source[name], pl.DataFrame) for name in _REQUIRED_TABLES):
        raise TypeError("materialized tables must be polars DataFrames")
    trades = source["normalized_trades"]
    hvn = build_um_hvn_lvn_location(source["profile_histogram"], trades)
    cvd = build_um_cumulative_delta_divergence(source["footprint_levels"], trades)
    vaw = build_um_value_area_width_regime(source["session_metrics"], trades)
    signals = {
        "hvn_lvn_location": _evaluate("hvn_lvn_location", hvn, _forward_rv900(trades, hvn), "forward_rv900", evidence_config),
        "cumulative_delta_divergence": _evaluate("cumulative_delta_divergence", cvd, _forward_i60(source["classified_trades"], cvd), "forward_i60", evidence_config),
        "value_area_width_regime": _evaluate("value_area_width_regime", vaw, _forward_rv900(trades, vaw), "forward_rv900", evidence_config),
        "prior_value_area_location": _unavailable("prior_value_area_location", "valid contemporaneous BBO/midpoint snapshots are absent"),
        "poc_magnet": _unavailable("poc_magnet", "passive-fill target requires BBO and a fill/fee model"),
        "session_vwap_deviation": _unavailable("session_vwap_deviation", "forward midpoint return requires valid BBO snapshots"),
        "cross_session_profile_gap": _unavailable("cross_session_profile_gap", "opening and horizon midpoint target requires valid BBO snapshots"),
        "liquidation_reversion": _unavailable("liquidation_reversion", "liquidation coverage is missing; no liquidation event was evaluated"),
    }
    return {"schema_version": 1, "run_path": None if run_path is None else str(run_path), "signals": signals}


def write_um_profile_backtest(report: Mapping[str, object], output: str | Path) -> None:
    with Path(output).open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate executable UM profile hypotheses from a materialized run.")
    parser.add_argument("--run", required=True, help="Materialized UM run directory")
    parser.add_argument("--output", required=True, help="Output JSON path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        report = run_um_profile_backtest(args.run)
        write_um_profile_backtest(report, args.output)
    except Exception as exc:
        print(f"error: UM profile backtest failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
