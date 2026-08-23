#!/usr/bin/env python3
"""Fixed May-trained direction gate on the inventory ping-pong proxy.

The probability model is trained separately for each asset on May 2026 only.
June and July are independently reset, held-out replays.  A score made after
completed footprint i may alter only the sides of the quote live during i+1.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import footprint_direction as direction
    from band_depth import BandDepthSeries, load_band_depth_cache
    from footprint300 import ASSETS, FootprintSeries, load_footprint_cache
    from inventory_pingpong_study import (
        MARKOUT_HORIZONS,
        QuoteDecision,
        _aggregate,
        _range_regimes,
        replay_month,
    )
except ImportError:  # pragma: no cover - supports package-style imports
    from . import footprint_direction as direction
    from .band_depth import BandDepthSeries, load_band_depth_cache
    from .footprint300 import ASSETS, FootprintSeries, load_footprint_cache
    from .inventory_pingpong_study import (
        MARKOUT_HORIZONS,
        QuoteDecision,
        _aggregate,
        _range_regimes,
        replay_month,
    )

HERE = Path(__file__).resolve().parent
TRAIN_MONTH = "2026-05"
REPLAY_MONTHS = ("2026-06", "2026-07")
MODEL_NAME = "combined"
MODEL_HORIZON = 1
LOW_PROBABILITY = 0.45
HIGH_PROBABILITY = 0.55
BASELINE_STRATEGY = "magnet_toxicity_inventory"


@dataclass(frozen=True, slots=True)
class DirectionSignal:
    """One causal combined-model score available after a footprint completes."""

    index: int
    probability_up: float | None
    depth_staleness_seconds: float | None
    depth_valid: bool


def _signal_reason(signal: DirectionSignal | None) -> str:
    if signal is None:
        return "missing_feature_row"
    if not signal.depth_valid:
        return "missing_or_invalid_depth"
    staleness = signal.depth_staleness_seconds
    if staleness is None or not math.isfinite(float(staleness)) or float(staleness) < 0.0:
        return "missing_or_invalid_depth"
    probability = signal.probability_up
    if probability is None or not math.isfinite(float(probability)):
        return "invalid_probability"
    probability = float(probability)
    if probability < 0.0 or probability > 1.0:
        return "invalid_probability"
    if probability < LOW_PROBABILITY:
        return "low_probability_disables_bid"
    if probability > HIGH_PROBABILITY:
        return "high_probability_disables_ask"
    return "neutral_probability_no_change"


def apply_direction_gate(
    decision: QuoteDecision,
    signal: DirectionSignal | None,
) -> tuple[QuoteDecision, str]:
    """Apply the predeclared side gate without changing price or retained size."""

    if signal is not None and int(signal.index) != int(decision.index):
        raise ValueError("direction signal index does not match quote decision")
    reason = _signal_reason(signal)
    if reason in {"missing_feature_row", "missing_or_invalid_depth", "invalid_probability"}:
        return replace(
            decision,
            bid=None,
            ask=None,
            bid_notional=0.0,
            ask_notional=0.0,
        ), reason
    if reason == "low_probability_disables_bid":
        return replace(decision, bid=None, bid_notional=0.0), reason
    if reason == "high_probability_disables_ask":
        return replace(decision, ask=None, ask_notional=0.0), reason
    return decision, reason


def _finite_staleness(signal: DirectionSignal | None) -> float | None:
    if signal is None or not signal.depth_valid:
        return None
    value = signal.depth_staleness_seconds
    if value is None or not math.isfinite(float(value)) or float(value) < 0.0:
        return None
    return float(value)


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95.0)),
        "maximum": float(np.max(array)),
    }


def _score_side_alignment(
    replay: Mapping[str, Any],
    signals: Mapping[int, DirectionSignal],
) -> dict[str, Any]:
    signed_scores: list[float] = []
    buy_probabilities: list[float] = []
    sell_probabilities: list[float] = []
    for fill in replay["fills_detail"]:
        signal = signals.get(int(fill["decision_index"]))
        if _signal_reason(signal) in {
            "missing_feature_row",
            "missing_or_invalid_depth",
            "invalid_probability",
        }:
            continue
        assert signal is not None and signal.probability_up is not None
        probability = float(signal.probability_up)
        side_sign = 1.0 if fill["side"] == "buy" else -1.0
        signed_scores.append(side_sign * (2.0 * probability - 1.0))
        (buy_probabilities if side_sign > 0.0 else sell_probabilities).append(probability)
    aligned = sum(value > 0.0 for value in signed_scores)
    return {
        "observations": len(signed_scores),
        "aligned_fills": aligned,
        "alignment_rate": float(aligned / len(signed_scores)) if signed_scores else None,
        "mean_signed_probability_edge": (
            float(np.mean(signed_scores)) if signed_scores else None
        ),
        "buy_fill_observations": len(buy_probabilities),
        "mean_probability_up_on_buy_fills": (
            float(np.mean(buy_probabilities)) if buy_probabilities else None
        ),
        "sell_fill_observations": len(sell_probabilities),
        "mean_probability_up_on_sell_fills": (
            float(np.mean(sell_probabilities)) if sell_probabilities else None
        ),
        "definition": "A fill is aligned when buy has p_up > 0.5 or sell has p_up < 0.5; mean signed edge is side_sign * (2*p_up-1).",
    }


def _comparison(baseline: Mapping[str, Any], gated: Mapping[str, Any]) -> dict[str, Any]:
    both_completed = (
        baseline["status"] == "completed" and gated["status"] == "completed"
    )
    result: dict[str, Any] = {
        "status": "comparable" if both_completed else "not_comparable",
        "reason": (
            "both_variants_completed"
            if both_completed
            else "unequal_censoring_at_inventory_cap"
        ),
        "both_folds_completed": both_completed,
    }
    for key in (
        "fills",
        "completed_cycles",
        "turnover_usd",
        "maker_fees_usd",
        "pnl_usd",
        "return",
        "maximum_drawdown",
    ):
        result[f"{key}_difference"] = (
            float(gated[key]) - float(baseline[key]) if both_completed else None
        )
    return result


def replay_directional_month(
    asset: str,
    series: FootprintSeries,
    month: str,
    signals_by_index: Mapping[int, DirectionSignal],
) -> dict[str, Any]:
    """Replay exact baseline and gated folds from an explicit causal score map."""

    if month not in REPLAY_MONTHS:
        raise ValueError(f"directional replay month must be one of {REPLAY_MONTHS!r}")
    if any(int(key) != int(signal.index) for key, signal in signals_by_index.items()):
        raise ValueError("direction signal mapping keys must equal signal indices")
    regimes = _range_regimes(series)
    baseline = replay_month(
        asset,
        series,
        BASELINE_STRATEGY,
        month,
        _regimes=regimes,
    )
    gate_reasons: Counter[str] = Counter()
    fully_skipped_reasons: Counter[str] = Counter()
    staleness_values: list[float] = []
    sides_removed = Counter()

    def transform(decision: QuoteDecision) -> QuoteDecision:
        signal = signals_by_index.get(decision.index)
        transformed, reason = apply_direction_gate(decision, signal)
        gate_reasons[reason] += 1
        staleness = _finite_staleness(signal)
        if staleness is not None:
            staleness_values.append(staleness)
        if decision.bid is not None and transformed.bid is None:
            sides_removed["bid"] += 1
        if decision.ask is not None and transformed.ask is None:
            sides_removed["ask"] += 1
        if transformed.bid is None and transformed.ask is None:
            if decision.bid is None and decision.ask is None and reason == "neutral_probability_no_change":
                fully_skipped_reasons["baseline_no_quote_capacity"] += 1
            elif reason in {
                "low_probability_disables_bid",
                "high_probability_disables_ask",
            }:
                fully_skipped_reasons["direction_gate_removed_last_live_side"] += 1
            else:
                fully_skipped_reasons[reason] += 1
        return transformed

    gated = replay_month(
        asset,
        series,
        BASELINE_STRATEGY,
        month,
        _regimes=regimes,
        _decision_transform=transform,
    )
    diagnostics = {
        "gate_reason_counts": dict(sorted(gate_reasons.items())),
        "fully_skipped_decisions": int(sum(fully_skipped_reasons.values())),
        "skipped_decision_reasons": dict(sorted(fully_skipped_reasons.items())),
        "live_sides_removed": {"bid": int(sides_removed["bid"]), "ask": int(sides_removed["ask"])},
        "valid_score_decisions": int(
            sum(
                gate_reasons[key]
                for key in (
                    "low_probability_disables_bid",
                    "high_probability_disables_ask",
                    "neutral_probability_no_change",
                )
            )
        ),
        "depth_staleness_seconds": _distribution(staleness_values),
        "baseline_score_side_alignment": _score_side_alignment(baseline, signals_by_index),
        "gated_score_side_alignment": _score_side_alignment(gated, signals_by_index),
    }
    return {
        "asset": asset,
        "month": month,
        "baseline": baseline,
        "gated": gated,
        "comparison": _comparison(baseline, gated),
        "diagnostics": diagnostics,
    }


def _weighted_markouts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for horizon in MARKOUT_HORIZONS:
        observations = sum(int(row["markouts"][str(horizon)]["observations"]) for row in rows)
        weighted_sum = sum(
            int(row["markouts"][str(horizon)]["observations"])
            * float(row["markouts"][str(horizon)]["mean_bps"])
            for row in rows
            if row["markouts"][str(horizon)]["mean_bps"] is not None
        )
        result[str(horizon)] = {
            "observations": observations,
            "mean_bps": float(weighted_sum / observations) if observations else None,
        }
    return result


def _variant_summary(folds: Sequence[Mapping[str, Any]], variant: str) -> dict[str, Any]:
    rows = [fold[variant] for fold in folds]
    summary = _aggregate(rows)
    summary["markouts"] = _weighted_markouts(rows)
    return summary


def _fold_key(fold: Mapping[str, Any]) -> dict[str, str]:
    return {"asset": str(fold["asset"]), "month": str(fold["month"])}


def _paired_difference(
    paired_folds: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Any],
    gated: Mapping[str, Any],
) -> dict[str, Any]:
    if not paired_folds:
        return {
            "status": "not_available",
            "reason": "no_folds_where_both_variants_completed",
            "fills_difference": None,
            "completed_cycles_difference": None,
            "turnover_usd_difference": None,
            "maker_fees_usd_difference": None,
            "pnl_usd_difference": None,
            "mean_return_difference": None,
            "worst_maximum_drawdown_difference": None,
        }
    return {
        "status": "comparable",
        "reason": "same_folds_and_both_variants_completed",
        "fills_difference": int(gated["fills"]) - int(baseline["fills"]),
        "completed_cycles_difference": (
            int(gated["completed_cycles"]) - int(baseline["completed_cycles"])
        ),
        "turnover_usd_difference": (
            float(gated["turnover_usd"]) - float(baseline["turnover_usd"])
        ),
        "maker_fees_usd_difference": (
            float(gated["maker_fees_usd"]) - float(baseline["maker_fees_usd"])
        ),
        "pnl_usd_difference": float(gated["pnl_usd"]) - float(baseline["pnl_usd"]),
        "mean_return_difference": (
            float(gated["mean_return"]) - float(baseline["mean_return"])
        ),
        "worst_maximum_drawdown_difference": (
            float(gated["worst_maximum_drawdown"])
            - float(baseline["worst_maximum_drawdown"])
        ),
    }


def _activity_record(
    fold: Mapping[str, Any],
    variant: str,
) -> dict[str, Any]:
    row = fold[variant]
    return {
        **_fold_key(fold),
        "variant": variant,
        "status": row["status"],
        "fills": int(row["fills"]),
        "completed_cycles": int(row["completed_cycles"]),
        "turnover_usd": float(row["turnover_usd"]),
        "maker_fees_usd": float(row["maker_fees_usd"]),
        "markouts": row["markouts"],
    }


def _rejected_prefix_totals(
    folds: Sequence[Mapping[str, Any]],
    variant: str,
) -> dict[str, Any]:
    rows = [
        fold[variant]
        for fold in folds
        if fold[variant]["status"] != "completed"
    ]
    return {
        "folds": len(rows),
        "fills": sum(int(row["fills"]) for row in rows),
        "completed_cycles": sum(int(row["completed_cycles"]) for row in rows),
        "turnover_usd": float(sum(float(row["turnover_usd"]) for row in rows)),
        "maker_fees_usd": float(
            sum(float(row["maker_fees_usd"]) for row in rows)
        ),
        "markouts": _weighted_markouts(rows),
    }


def _comparison_summary(folds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    paired = [
        fold
        for fold in folds
        if fold["baseline"]["status"] == "completed"
        and fold["gated"]["status"] == "completed"
    ]
    unmatched = [
        fold
        for fold in folds
        if fold["baseline"]["status"] != "completed"
        or fold["gated"]["status"] != "completed"
    ]
    baseline = _variant_summary(paired, "baseline")
    gated = _variant_summary(paired, "gated")
    rejected_records = [
        _activity_record(fold, variant)
        for fold in unmatched
        for variant in ("baseline", "gated")
        if fold[variant]["status"] != "completed"
    ]
    unpaired_completed_records = [
        {
            **_activity_record(fold, variant),
            "pnl_usd": float(fold[variant]["pnl_usd"]),
            "return": float(fold[variant]["return"]),
            "maximum_drawdown": float(fold[variant]["maximum_drawdown"]),
        }
        for fold in unmatched
        for variant in ("baseline", "gated")
        if fold[variant]["status"] == "completed"
    ]
    return {
        "paired_completed_performance": {
            "label": "Full-fold performance on the identical set of folds where both variants completed.",
            "fold_count": len(paired),
            "folds": [_fold_key(fold) for fold in paired],
            "baseline": baseline,
            "gated": gated,
            "difference": _paired_difference(paired, baseline, gated),
        },
        "non_comparable_folds": {
            "label": "No variant differences are defined because at least one variant was censored at the inventory cap.",
            "fold_count": len(unmatched),
            "folds": [
                {
                    **_fold_key(fold),
                    "baseline_status": fold["baseline"]["status"],
                    "gated_status": fold["gated"]["status"],
                    "comparison_status": fold["comparison"]["status"],
                    "comparison_reason": fold["comparison"]["reason"],
                }
                for fold in unmatched
            ],
        },
        "unpaired_completed_activity": {
            "label": "Completed full-fold records whose counterpart was rejected; retained for accounting, not a gate comparison.",
            "records": unpaired_completed_records,
        },
        "rejected_prefix_activity": {
            "label": "Activity before cap termination; not full-fold performance and not comparable to a completed counterpart.",
            "records": rejected_records,
            "totals": {
                variant: _rejected_prefix_totals(unmatched, variant)
                for variant in ("baseline", "gated")
            },
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render matched full-fold comparisons and separately labeled censored activity."""

    protocol = study["protocol"]
    paired = study["summary"]["paired_completed_performance"]
    lines = [
        "# Direction-Gated Inventory Ping-Pong Study",
        "",
        "## Fixed protocol",
        "",
        "This is an aggressor-touch proxy, **not executable liquidity, L2/L3 queue simulation, or a deployable strategy**. Binance Vision `bookDepth` values are aggregate sizes at percentage bands, not top-of-book size.",
        f"- Model: per-asset `{protocol['model']}` logistic model, horizon {protocol['model_horizon_footprints']}, trained on {protocol['training_month_utc']} only with fixed L2={protocol['l2']}. Coefficients are frozen before validation/test replay.",
        f"- Replay: independent $100 folds for {', '.join(protocol['replay_months_utc'])}; baseline is the exact `{protocol['baseline_strategy']}` replay.",
        f"- Gate: p_up < {protocol['bid_disable_below']:.2f} disables bid; p_up > {protocol['ask_disable_above']:.2f} disables ask; inclusive boundary scores leave both baseline sides unchanged. Missing/invalid required depth disables both.",
        "- Timing: a score uses only records timestamped no later than footprint i completion, changes only quote sides after i, and the quote is tested only against i+1 aggressor extrema.",
        "- The gate never changes quote price, retained-side notional, fill proxy, cost, cap, lifecycle, markout, or terminal-liquidation accounting.",
        f"- Rejected folds: baseline {study['rejected_folds']['baseline']}, gated {study['rejected_folds']['gated']}, either variant {study['rejected_folds']['any_variant']} (first inventory-cap breach terminates only that fold).",
        "",
        "## Full-fold comparability",
        "",
        "PnL, return, drawdown, and activity differences are defined only when both variants complete the same fold. A cap-rejected prefix is never compared with a completed fold.",
    ]
    for asset in protocol["assets"]:
        asset_sections = study["asset_summary"][asset]
        paired_months = [
            item["month"]
            for item in asset_sections["paired_completed_performance"]["folds"]
        ]
        censored_months = [
            item["month"] for item in asset_sections["non_comparable_folds"]["folds"]
        ]
        if censored_months:
            lines.append(
                f"- **{asset}: the gate cannot be compared full-fold for {', '.join(censored_months)}** because at least one variant was rejected; every per-fold delta is null."
            )
        if paired_months:
            lines.append(
                f"- **{asset}: paired completed deltas are valid for {', '.join(paired_months)}** because both variants completed the identical folds."
            )
    lines.extend([
        "",
        "### Aggregate performance on paired completed folds only",
        "",
    ])
    if paired["fold_count"]:
        lines.extend([
            "| variant | paired folds | fills | cycles | turnover $ | fees $ | PnL $ | mean return | worst MDD | m1 bps | m3 bps | m10 bps |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for variant in ("baseline", "gated"):
            row = paired[variant]
            lines.append(
                f"| {variant} | {row['folds']} | {row['fills']} | {row['completed_cycles']} | {_fmt(row['turnover_usd'])} | {_fmt(row['maker_fees_usd'])} | {_fmt(row['pnl_usd'])} | {_fmt(100*row['mean_return'])}% | {_fmt(100*row['worst_maximum_drawdown'])}% | {_fmt(row['markouts']['1']['mean_bps'])} | {_fmt(row['markouts']['3']['mean_bps'])} | {_fmt(row['markouts']['10']['mean_bps'])} |"
            )
        difference = paired["difference"]
        lines.extend([
            "",
            f"Paired aggregate delta status: **{difference['status']}** (`{difference['reason']}`). Gate minus baseline: fills {_fmt(difference['fills_difference'])}, cycles {_fmt(difference['completed_cycles_difference'])}, turnover ${_fmt(difference['turnover_usd_difference'])}, fees ${_fmt(difference['maker_fees_usd_difference'])}, PnL ${_fmt(difference['pnl_usd_difference'])}, mean return {_fmt(100*difference['mean_return_difference'])} percentage points, worst MDD {_fmt(100*difference['worst_maximum_drawdown_difference'])} percentage points.",
        ])
    else:
        lines.append("No folds had both variants complete; no aggregate performance delta is defined.")

    lines.extend([
        "",
        "### Per-fold paired completed deltas",
        "",
        "| asset | month | fills Δ | cycles Δ | turnover $ Δ | fees $ Δ | PnL $ Δ | return Δ pp | MDD Δ pp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for fold in study["folds"]:
        comparison = fold["comparison"]
        if comparison["status"] != "comparable":
            continue
        lines.append(
            f"| {fold['asset']} | {fold['month']} | {_fmt(comparison['fills_difference'])} | {_fmt(comparison['completed_cycles_difference'])} | {_fmt(comparison['turnover_usd_difference'])} | {_fmt(comparison['maker_fees_usd_difference'])} | {_fmt(comparison['pnl_usd_difference'])} | {_fmt(100*comparison['return_difference'])} | {_fmt(100*comparison['maximum_drawdown_difference'])} |"
        )

    lines.extend([
        "",
        "### Non-comparable folds",
        "",
        "| asset | month | baseline status | gated status | comparison status | reason |",
        "|---|---|---|---|---|---|",
    ])
    for item in study["summary"]["non_comparable_folds"]["folds"]:
        lines.append(
            f"| {item['asset']} | {item['month']} | {item['baseline_status']} | {item['gated_status']} | {item['comparison_status']} | `{item['comparison_reason']}` |"
        )

    lines.extend([
        "",
        "## Rejected-prefix activity (not full-fold performance)",
        "",
        "These fills, turnover, fees, and markouts occurred only before cap termination. They are accounting records, not gate-performance comparisons.",
        "",
        "| asset | month | variant | fills | cycles | turnover $ | fees $ | m1 bps | m3 bps | m10 bps |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in study["summary"]["rejected_prefix_activity"]["records"]:
        lines.append(
            f"| {row['asset']} | {row['month']} | {row['variant']} | {row['fills']} | {row['completed_cycles']} | {_fmt(row['turnover_usd'])} | {_fmt(row['maker_fees_usd'])} | {_fmt(row['markouts']['1']['mean_bps'])} | {_fmt(row['markouts']['3']['mean_bps'])} | {_fmt(row['markouts']['10']['mean_bps'])} |"
        )

    lines.extend([
        "",
        "## Unpaired completed records (not a gate comparison)",
        "",
        "A completed record listed here is retained in full, but its rejected counterpart makes every cross-variant delta invalid.",
        "",
        "| asset | month | variant | fills | turnover $ | fees $ | PnL $ | return | MDD |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in study["summary"]["unpaired_completed_activity"]["records"]:
        lines.append(
            f"| {row['asset']} | {row['month']} | {row['variant']} | {row['fills']} | {_fmt(row['turnover_usd'])} | {_fmt(row['maker_fees_usd'])} | {_fmt(row['pnl_usd'])} | {_fmt(100*row['return'])}% | {_fmt(100*row['maximum_drawdown'])}% |"
        )

    lines.extend(["", "## Gate and score diagnostics", ""])
    for fold in study["folds"]:
        diagnostics = fold["diagnostics"]
        stale = diagnostics["depth_staleness_seconds"]
        alignment = diagnostics["gated_score_side_alignment"]
        lines.extend([
            f"### {fold['asset']} {fold['month']}",
            "",
            f"- Gate reasons: `{json.dumps(diagnostics['gate_reason_counts'], sort_keys=True)}`",
            f"- Fully skipped decisions: {diagnostics['fully_skipped_decisions']}; reasons: `{json.dumps(diagnostics['skipped_decision_reasons'], sort_keys=True)}`",
            f"- Live sides removed: bid {diagnostics['live_sides_removed']['bid']}, ask {diagnostics['live_sides_removed']['ask']}.",
            f"- Depth staleness seconds: n={stale['count']}, mean={_fmt(stale['mean'])}, median={_fmt(stale['median'])}, p95={_fmt(stale['p95'])}, max={_fmt(stale['maximum'])}.",
            f"- Gated fill score-side alignment: {alignment['aligned_fills']}/{alignment['observations']} ({_fmt(None if alignment['alignment_rate'] is None else 100*alignment['alignment_rate'])}%), mean signed probability edge {_fmt(alignment['mean_signed_probability_edge'])}.",
            "",
        ])
    lines.extend(["## Frozen May model parameters", ""])
    for asset in protocol["assets"]:
        lines.extend([
            f"### {asset}",
            "",
            "```json",
            json.dumps(study["models"][asset], indent=2, sort_keys=True, allow_nan=False),
            "```",
            "",
        ])
    lines.extend([
        "## Interpretation limits",
        "",
        "- June is validation and July is held-out test; neither month selects, ranks, or tunes the model or thresholds.",
        "- The baseline and gate share exact quote construction, aggressor-touch fills, fees, cap rail, account lifecycle, markouts, and terminal close semantics.",
        "- Full fill-level and cap-breach records remain in each raw JSON fold. Comparison fields are null whenever either variant is rejected.",
        "",
    ])
    return "\n".join(lines)



def _row_staleness_seconds(row: Any) -> float | None:
    timestamp = getattr(row, "depth_timestamp_ms", None)
    end_ms = getattr(row, "end_ms", None)
    staleness = getattr(row, "depth_staleness_seconds", None)
    if timestamp is None or end_ms is None or staleness is None:
        return None
    timestamp = float(timestamp)
    end_ms = float(end_ms)
    staleness = float(staleness)
    if not all(math.isfinite(value) for value in (timestamp, end_ms, staleness)):
        return None
    if timestamp < 0.0 or timestamp > end_ms or staleness < 0.0:
        return None
    expected = (end_ms - timestamp) / 1_000.0
    if not math.isclose(staleness, expected, rel_tol=1e-12, abs_tol=1e-12):
        return None
    return staleness




# Model integration is defined against footprint_direction's fixed public API below.
def build_study(
    footprints: Mapping[str, FootprintSeries],
    depths: Mapping[str, BandDepthSeries],
) -> dict[str, Any]:
    """Train fixed May models, freeze them, and replay June/July only."""

    if set(footprints) != set(ASSETS) or set(depths) != set(ASSETS):
        raise ValueError(f"footprints and depths must each contain exactly {ASSETS!r}")
    feature_rows = direction.build_feature_rows(footprints, depths)
    signals_by_asset: dict[str, dict[int, DirectionSignal]] = {}
    model_records: dict[str, Any] = {}
    for asset in ASSETS:
        asset_rows = feature_rows[asset]
        matrix = direction.build_causal_matrix(
            asset_rows,
            MODEL_HORIZON,
            MODEL_NAME,
            "May",
        )
        model = direction.fit_fixed_logistic(matrix)
        model_records[asset] = direction.model_document(model)
        scores: dict[int, DirectionSignal] = {}
        probabilities = direction.predict_rows(model, asset_rows)
        for row, probability in zip(asset_rows, probabilities):
            if row.split not in {"June", "July"}:
                continue
            probability_value = (
                float(probability) if math.isfinite(float(probability)) else None
            )
            staleness = _row_staleness_seconds(row)
            scores[int(row.index)] = DirectionSignal(
                index=int(row.index),
                probability_up=probability_value,
                depth_staleness_seconds=staleness,
                depth_valid=bool(staleness is not None and probability_value is not None),
            )
        signals_by_asset[asset] = scores
    folds = [
        replay_directional_month(asset, footprints[asset], month, signals_by_asset[asset])
        for asset in ASSETS
        for month in REPLAY_MONTHS
    ]
    return {
        "study": "fixed direction gate on inventory ping-pong aggressor-touch proxy",
        "status": "cap_violation" if any(
            fold[variant]["status"] == "cap_violation"
            for fold in folds
            for variant in ("baseline", "gated")
        ) else "completed",
        "research_classification": "exploratory_source_already_accessed",
        "protocol": {
            "assets": list(ASSETS),
            "training_month_utc": TRAIN_MONTH,
            "replay_months_utc": list(REPLAY_MONTHS),
            "split_roles": {
                "April": "warmup_only",
                "May": "train_preprocessing_and_coefficients",
                "June": "validation",
                "July": "held_out_test",
            },
            "model": MODEL_NAME,
            "model_horizon_footprints": MODEL_HORIZON,
            "l2": 1.0,
            "bid_disable_below": LOW_PROBABILITY,
            "ask_disable_above": HIGH_PROBABILITY,
            "baseline_strategy": BASELINE_STRATEGY,
            "missing_or_invalid_depth": "disable_both_sides",
            "baseline_reuse": "inventory_pingpong_study.replay_month called unchanged for baseline; gated replay calls the same function with a side-only decision transform.",
            "selection_policy": "May alone fits preprocessing and coefficients. June and July never select, rank, or tune models or thresholds.",
            "combined_features": [
                "normalized_notional_delta",
                "log_trade_speed_relative_to_strictly_prior_300_footprint_median",
                "log_notional_speed_relative_to_strictly_prior_300_footprint_median",
                "buyer_vs_seller_mean_trade_size_imbalance",
                "eight_footprint_poc_migration_normalized_by_causal_trailing_range",
                "base_depth_imbalance_0.2_percent",
                "base_depth_imbalance_1_percent",
                "base_depth_imbalance_5_percent",
                "log_total_notional_0.2_percent_relative_to_strictly_prior_300_snapshot_median",
                "imbalance_0.2_percent_change_from_previous_distinct_depth_snapshot",
                "depth_staleness_seconds",
            ],
            "preprocessing": "May 1/99-percentile winsorization and May mean/std standardization only; intercept included; fixed L2=1 deterministic Newton fit.",
            "book_depth_interpretation": "Aggregate bid/ask size at percentage bands, not top-of-book size, L2 queue, or executable liquidity.",
        },
        "models": model_records,
        "rejected_folds": {
            variant: sum(
                fold[variant]["status"] == "cap_violation" for fold in folds
            )
            for variant in ("baseline", "gated")
        } | {
            "any_variant": sum(
                any(fold[variant]["status"] == "cap_violation" for variant in ("baseline", "gated"))
                for fold in folds
            )
        },
        "summary": _comparison_summary(folds),
        "asset_summary": {
            asset: _comparison_summary(
                [fold for fold in folds if fold["asset"] == asset]
            )
            for asset in ASSETS
        },
        "folds": folds,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footprint-cache-path", type=Path, required=True)
    parser.add_argument("--depth-cache-path", type=Path, required=True)
    parser.add_argument("--footprint-manifest-fingerprint", default=None)
    parser.add_argument("--depth-source-fingerprint", default=None)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    footprints = load_footprint_cache(
        args.footprint_cache_path,
        manifest_fingerprint=args.footprint_manifest_fingerprint,
    )
    depths = load_band_depth_cache(
        args.depth_cache_path,
        source_fingerprint=args.depth_source_fingerprint,
    )
    study = build_study(footprints, depths)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "directional_pingpong_study.json"
    markdown_path = args.output_dir / "DIRECTIONAL_PINGPONG_STUDY.md"
    json_path.write_text(
        json.dumps(study, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(study), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path), "folds": len(study["folds"])}, sort_keys=True))
    return 0


__all__ = [
    "DirectionSignal",
    "LOW_PROBABILITY",
    "HIGH_PROBABILITY",
    "apply_direction_gate",
    "replay_directional_month",
    "build_study",
    "render_markdown",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
