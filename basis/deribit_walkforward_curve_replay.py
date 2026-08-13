#!/usr/bin/env python3
"""Purged walk-forward replay of the Deribit BTC_USDC calendar curve.

This module intentionally delegates quote loading, lifecycle attachment, curve signal
construction, exact endpoint selection, and contract metadata validation to
``deribit_calendar_curve_sim``.  It adds only the time-series split and the
fail-closed economics/reporting layer.
"""
from __future__ import annotations

import argparse
import bisect
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import numpy as np
import pandas as pd

OUT = Path("basis/out/deribit_walkforward_curve_replay.json")
SPECS = Path("basis/out/deribit_instrument_specs.json")


def _load_curve_module() -> ModuleType:
    """Import the local simulator both as a script and as an imported module."""
    try:
        import deribit_calendar_curve_sim as module
        return module
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location(
            "deribit_calendar_curve_sim", Path(__file__).with_name("deribit_calendar_curve_sim.py")
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("unable to load deribit calendar-curve simulator")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


curve = _load_curve_module()


def _stats(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0, "mean": None, "median": None, "minimum": None, "positive_rate": None}
    return {
        "count": int(len(array)), "mean": float(array.mean()), "median": float(np.median(array)),
        "minimum": float(array.min()), "positive_rate": float((array > 0).mean()),
    }


def build_purged_folds(
    decisions: Iterable[int], *, train_buckets: int, oos_buckets: int,
    max_holding_ms: int, latency_ms: int,
) -> list[dict[str, Any]]:
    """Return chronological folds whose train and OOS decisions cannot overlap.

    The gap begins immediately after the last training decision and lasts at
    least the longest evaluated holding horizon plus the configured latency.
    Decisions in that interval are neither fitting observations nor OOS trades.
    """
    if train_buckets < 1 or oos_buckets < 1:
        raise ValueError("train_buckets and oos_buckets must be positive")
    if max_holding_ms < 0 or latency_ms < 0:
        raise ValueError("holding horizon and latency must be non-negative")
    ordered = sorted({int(value) for value in decisions})
    separation_ms = int(max_holding_ms) + int(latency_ms)
    folds: list[dict[str, Any]] = []
    cursor = train_buckets
    while cursor < len(ordered):
        train = ordered[cursor - train_buckets:cursor]
        first_oos = bisect.bisect_left(ordered, train[-1] + separation_ms, lo=cursor)
        if first_oos >= len(ordered):
            break
        oos = ordered[first_oos:first_oos + oos_buckets]
        if not oos:
            break
        folds.append({
            "fold": len(folds) + 1,
            "train_decisions": train,
            "purged_decisions": ordered[cursor:first_oos],
            "oos_decisions": oos,
            "separation_ms": separation_ms,
        })
        cursor = first_oos + len(oos)
    return folds


def fit_entry_threshold(
    training_pairs: pd.DataFrame, *, quantile: float, minimum_z_spread: float,
) -> float | None:
    """Fit a single entry cutoff from finite training z-spreads only."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("threshold quantile must be in [0, 1]")
    if not math.isfinite(minimum_z_spread):
        raise ValueError("minimum_z_spread must be finite")
    if training_pairs.empty or "z_spread" not in training_pairs:
        return None
    values = pd.to_numeric(training_pairs["z_spread"], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return float(max(minimum_z_spread, np.quantile(values, quantile)))


def select_oos_pairs(
    pairs: pd.DataFrame, oos_decisions: Iterable[int], frozen_threshold: float | None,
) -> pd.DataFrame:
    """Apply a previously fitted threshold; this function never re-fits it."""
    if frozen_threshold is None or pairs.empty:
        return pairs.iloc[0:0].copy()
    selected_decisions = {int(value) for value in oos_decisions}
    z_spread = pd.to_numeric(pairs["z_spread"], errors="coerce")
    return pairs.loc[
        pairs["decision_ms"].astype("int64").isin(selected_decisions)
        & z_spread.ge(float(frozen_threshold))
        & np.isfinite(z_spread),
    ].copy()


def exact_markouts(
    signals: pd.DataFrame, pairs: pd.DataFrame, quotes: pd.DataFrame,
    horizons_ms: dict[str, int],
) -> pd.DataFrame:
    """Use the simulator's strict pair-owned exact endpoint implementation."""
    return curve.evaluate_markouts(
        signals, pairs, horizons_ms, endpoint_quotes=quotes,
        max_quote_age_ms=curve.MAX_QUOTE_AGE_MS,
        max_leg_skew_ms=curve.MAX_LEG_SKEW_MS,
    )


def expected_endpoint_count(pairs: pd.DataFrame, horizons_ms: dict[str, int]) -> int:
    """Count non-expired pair/horizon endpoints that must exist before PnL is claimed."""
    count = 0
    for pair in pairs.to_dict("records"):
        for horizon in horizons_ms.values():
            target = int(pair["decision_ms"]) + int(horizon)
            if target < int(pair["cheap_expiry_ms"]) and target < int(pair["rich_expiry_ms"]):
                count += 1
    return count


def _spec_index(specs_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["instrument_name"]): row
        for row in specs_payload.get("normalized_instruments", [])
        if row.get("instrument_name")
    }


def economics_blockers(
    pairs: pd.DataFrame, markouts: pd.DataFrame, specs: dict[str, dict[str, Any]],
    horizons_ms: dict[str, int],
) -> list[str]:
    """Return all reasons a report must not turn diagnostics into net PnL."""
    blockers: set[str] = set()
    if pairs.empty:
        blockers.add("no OOS signals met a training-frozen threshold")
        return sorted(blockers)
    expected = expected_endpoint_count(pairs, horizons_ms)
    if expected == 0:
        blockers.add("no OOS pair/horizon survived the pre-expiry endpoint rule")
    elif len(markouts) != expected:
        blockers.add(
            f"strict exact synchronized endpoint coverage is incomplete: {len(markouts)} of {expected} required pair/horizons"
        )
    for pair in pairs.to_dict("records"):
        for key in (str(pair["cheap_future"]), str(pair["rich_future"])):
            name = key.split(":", 1)[-1]
            _, _, reason = curve.verified_linear_metadata(specs.get(name), int(pair["decision_ms"]))
            if reason:
                blockers.add(f"{key}: {reason}")
    return sorted(blockers)


def worst_credible_stress(markouts: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, Any]:
    """Summarize adverse *observed* BBO/receive-time scenarios without inventing PnL.

    The replay has bucket-selected books rather than an order-event tape.  The
    credible stress is therefore limited to the worst observed two-leg crossing
    and the largest observed receive-time skews that already passed the strict
    endpoint gate.  No assumed fee, price drift, or PnL is added here.
    """
    if markouts.empty:
        return {
            "status": "unavailable", "diagnostic_only": True,
            "reason": "no exact synchronized OOS endpoints passed freshness and skew controls",
            "scenarios": [],
        }
    worst = markouts.loc[markouts["gross_executable_markout_bps"].idxmin()]
    entry_skew = _stats(pd.to_numeric(pairs.get("receive_skew_ms", pd.Series(dtype=float)), errors="coerce"))
    exit_skew = _stats(pd.to_numeric(markouts["exit_receive_skew_ms"], errors="coerce"))
    scenarios = [
        {
            "name": "worst_observed_two_leg_bbo_cross",
            "entry_ms": int(worst["entry_ms"]), "target_ms": int(worst["target_ms"]),
            "horizon": str(worst["horizon"]),
            "gross_executable_markout_bps": float(worst["gross_executable_markout_bps"]),
            "entry_crossing_cost_bps": float(worst["entry_crossing_cost_bps"]),
            "exit_crossing_cost_bps": float(worst["exit_crossing_cost_bps"]),
        },
        {
            "name": "largest_observed_entry_receive_skew",
            "maximum_receive_skew_ms": entry_skew["minimum"] if entry_skew["count"] == 1 else None if entry_skew["count"] == 0 else float(pd.to_numeric(pairs["receive_skew_ms"], errors="coerce").max()),
            "observations": entry_skew["count"],
        },
        {
            "name": "largest_observed_exit_receive_skew",
            "maximum_receive_skew_ms": exit_skew["minimum"] if exit_skew["count"] == 1 else None if exit_skew["count"] == 0 else float(pd.to_numeric(markouts["exit_receive_skew_ms"], errors="coerce").max()),
            "observations": exit_skew["count"],
        },
    ]
    return {
        "status": "adverse" if float(worst["gross_executable_markout_bps"]) <= 0.0 else "observed",
        "diagnostic_only": True,
        "reason": "Observed BBO and receive-time stress is a markout diagnostic, not net PnL.",
        "scenarios": scenarios,
    }


def _fold_window(decisions: list[int]) -> dict[str, Any]:
    return {
        "count": len(decisions),
        "first_decision_ms": None if not decisions else int(decisions[0]),
        "last_decision_ms": None if not decisions else int(decisions[-1]),
    }


def build_report(
    quotes: pd.DataFrame, completed_through: int, specs_path: Path = SPECS, *,
    train_buckets: int = 1_440, oos_buckets: int = 720, latency_ms: int = 5_000,
    threshold_quantile: float = 0.75, minimum_z_spread: float = curve.PAIR_Z_THRESHOLD,
    horizons_ms: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed, deterministic Deribit-only walk-forward report."""
    horizons = dict(curve.HORIZONS_MS if horizons_ms is None else horizons_ms)
    if not horizons or any(int(value) <= 0 for value in horizons.values()):
        raise ValueError("at least one positive holding horizon is required")
    signals = curve.construct_curve_signals(quotes)
    raw_pairs = curve.candidate_pairs(signals, z_threshold=-math.inf)
    decisions = sorted(int(value) for value in signals["decision_ms"].unique()) if not signals.empty else []
    folds = build_purged_folds(
        decisions, train_buckets=train_buckets, oos_buckets=oos_buckets,
        max_holding_ms=max(int(value) for value in horizons.values()), latency_ms=latency_ms,
    )
    specs_payload = json.loads(specs_path.read_text()) if specs_path.exists() else {}
    specs = _spec_index(specs_payload)
    fold_reports: list[dict[str, Any]] = []
    selected_parts: list[pd.DataFrame] = []
    markout_parts: list[pd.DataFrame] = []
    all_blockers: set[str] = set()
    for fold in folds:
        train_pairs = raw_pairs[raw_pairs["decision_ms"].isin(fold["train_decisions"])]
        threshold = fit_entry_threshold(
            train_pairs, quantile=threshold_quantile, minimum_z_spread=minimum_z_spread,
        )
        selected = select_oos_pairs(raw_pairs, fold["oos_decisions"], threshold)
        markouts = exact_markouts(signals, selected, quotes, horizons)
        blockers = economics_blockers(selected, markouts, specs, horizons)
        all_blockers.update(blockers)
        selected_parts.append(selected)
        markout_parts.append(markouts)
        fold_reports.append({
            "fold": fold["fold"],
            "training": _fold_window(fold["train_decisions"]),
            "purge_embargo": {
                "required_separation_ms": fold["separation_ms"],
                "max_holding_horizon_ms": max(int(value) for value in horizons.values()),
                "configured_latency_ms": int(latency_ms),
                **_fold_window(fold["purged_decisions"]),
            },
            "oos": _fold_window(fold["oos_decisions"]),
            "frozen_entry_configuration": {
                "z_spread_quantile": float(threshold_quantile),
                "minimum_z_spread": float(minimum_z_spread),
                "training_pair_observations": int(len(train_pairs)),
                "frozen_z_spread_threshold": threshold,
            },
            "selected_oos_pairs": int(len(selected)),
            "expected_exact_pair_horizons": expected_endpoint_count(selected, horizons),
            "exact_pair_horizons": int(len(markouts)),
            "economics_blockers": blockers,
            "stress": worst_credible_stress(markouts, selected),
        })
    selected_pairs = pd.concat(selected_parts, ignore_index=True) if selected_parts else raw_pairs.iloc[0:0].copy()
    markouts = pd.concat(markout_parts, ignore_index=True) if markout_parts else pd.DataFrame()
    if not folds:
        all_blockers.add("insufficient chronological signal buckets for one purged walk-forward fold")
    if not selected_pairs.empty and not markouts.empty and not all_blockers:
        # The simulator applies only the observed per-instrument taker fees here;
        # stress assumptions remain separate diagnostics rather than PnL inputs.
        pnl_rows = curve.all_taker_scenarios(markouts, specs, slippage_bps_per_leg=0.0)
        if len(pnl_rows) != len(markouts):
            all_blockers.add("one or more exact OOS markouts could not be sized with verified point-in-time economics")
            pnl_rows = []
    else:
        pnl_rows = []
    pnl_frame = pd.DataFrame(pnl_rows)
    if all_blockers:
        pnl_status = "unavailable"
        net_pnl: dict[str, Any] | None = None
        decision_status = "blocked"
        decision_reason = "Net PnL is unavailable because required point-in-time economics or exact endpoint coverage failed closed."
    else:
        net_pnl = {label: _stats(pnl_frame.loc[pnl_frame["horizon"].eq(label), "net_return_bps"]) for label in horizons}
        adverse = any(result["count"] and result["median"] <= 0.0 for result in net_pnl.values())
        pnl_status = "available"
        decision_status = "rejected" if adverse else "not_promoted"
        decision_reason = (
            "At least one OOS observed-fee net-PnL horizon is non-positive."
            if adverse else "Positive diagnostics do not override the no-promotion research decision."
        )
    return {
        "method": {
            "venue": "Deribit only; no Binance data, input, execution, or hedge is loaded.",
            "decision_bucket_ms": curve.BUCKET_MS,
            "signal_and_lifecycle_primitives": "Reuses deribit_calendar_curve_sim quote fetch, lifecycle, signal, pair, and exact endpoint primitives.",
            "folding": "Chronological rolling train/OOS folds; every train/OOS boundary purges and embargoes at least max holding horizon plus configured latency.",
            "thresholding": "Each OOS fold uses only its serialized training-frozen z-spread quantile threshold; OOS values never tune it.",
            "endpoints": "Both future legs must have exact target decision buckets, freshness <= configured simulator maximum, and receive skew <= configured simulator maximum; no nearest/as-of substitution.",
            "economics": "Net PnL uses no default fee or multiplier. It is emitted only when the reused decision-valid official metadata gate verifies both legs and observed taker fees.",
        },
        "coverage": {
            "completed_through_ms": int(completed_through),
            "quote_rows": int(len(quotes)), "signal_buckets": len(decisions),
            "raw_candidate_pairs": int(len(raw_pairs)), "walk_forward_folds": len(folds),
        },
        "folds": fold_reports,
        "summary": {
            "decision": decision_status, "decision_reason": decision_reason,
            "trade_pnl_status": pnl_status, "net_pnl_bps": net_pnl,
            "oos_selected_pairs": int(len(selected_pairs)), "exact_oos_pair_horizons": int(len(markouts)),
            "pnl_blockers": sorted(all_blockers),
            "no_promotion": True,
        },
        "diagnostics": {
            "oos_gross_executable_markout_bps": _stats(
                [] if markouts.empty else markouts["gross_executable_markout_bps"]
            ),
            "worst_credible_legging_latency": worst_credible_stress(markouts, selected_pairs),
            "note": "These stress diagnostics are not PnL when point-in-time economics are unavailable.",
        },
        "limitations": [
            "A current metadata snapshot cannot establish historical contract semantics or fees; this report blocks net PnL unless the decision-valid metadata gate passes.",
            "Exact endpoint coverage is required for every non-expired selected pair/horizon before report-level net PnL is available.",
            "Observed BBO markouts do not model queue position, fills, or unobserved intrabucket price paths.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--specs", type=Path, default=SPECS)
    parser.add_argument("--train-buckets", type=int, default=1_440)
    parser.add_argument("--oos-buckets", type=int, default=720)
    parser.add_argument("--latency-ms", type=int, default=5_000)
    parser.add_argument("--threshold-quantile", type=float, default=0.75)
    parser.add_argument("--minimum-z-spread", type=float, default=curve.PAIR_Z_THRESHOLD)
    args = parser.parse_args()
    quotes, completed = curve.fetch_quotes()
    quotes = curve.attach_lifecycle(quotes, completed)
    report = build_report(
        quotes, completed, args.specs, train_buckets=args.train_buckets,
        oos_buckets=args.oos_buckets, latency_ms=args.latency_ms,
        threshold_quantile=args.threshold_quantile, minimum_z_spread=args.minimum_z_spread,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
