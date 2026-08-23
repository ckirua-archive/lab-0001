#!/usr/bin/env python3
"""Causal HMA trend-state pullback portfolio study.

The HMA state is a permission layer, not a moving-average crossover signal.
Only a completed five-minute bar can set a target; that target is executed at
next bar's raw VWAP and held until the next two-hour execution.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

HERE = Path(__file__).resolve().parent
BAR_MINUTES = 5
REBALANCE_BARS = 24  # Two hours.
VWAP_WINDOW = 12  # One hour of preceding completed bars.
PULLBACK_LOOKBACK = 12  # One hour in which a pullback may recover.
PERSISTENCE_STEPS = 3  # Current plus two previous two-hour states.
FLOW_WINDOW = 3  # Fifteen-minute signed-volume imbalance.
FLOW_CONFIRMATION = 0.10
COST_BPS_PER_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_TURNOVER / 10_000.0
CONFIGURATIONS = (
    {"name": "hma_2h_8h_pullback_25bps", "fast_hma_bars": 24, "slow_hma_bars": 96, "pullback_bps": 25.0},
    {"name": "hma_2h_8h_pullback_50bps", "fast_hma_bars": 24, "slow_hma_bars": 96, "pullback_bps": 50.0},
    {"name": "hma_2h_8h_pullback_100bps", "fast_hma_bars": 24, "slow_hma_bars": 96, "pullback_bps": 100.0},
    {"name": "hma_4h_16h_pullback_25bps", "fast_hma_bars": 48, "slow_hma_bars": 192, "pullback_bps": 25.0},
    {"name": "hma_4h_16h_pullback_50bps", "fast_hma_bars": 48, "slow_hma_bars": 192, "pullback_bps": 50.0},
    {"name": "hma_4h_16h_pullback_100bps", "fast_hma_bars": 48, "slow_hma_bars": 192, "pullback_bps": 100.0},
    {"name": "hma_6h_24h_pullback_25bps", "fast_hma_bars": 72, "slow_hma_bars": 288, "pullback_bps": 25.0},
    {"name": "hma_6h_24h_pullback_50bps", "fast_hma_bars": 72, "slow_hma_bars": 288, "pullback_bps": 50.0},
    {"name": "hma_6h_24h_pullback_100bps", "fast_hma_bars": 72, "slow_hma_bars": 288, "pullback_bps": 100.0},
)


def weighted_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    """Trailing WMA, with each value at t using bars through completed bar t."""
    if period < 1:
        raise ValueError("period must be positive")
    weights = np.arange(1.0, period + 1.0)
    result = np.full(values.shape, np.nan, dtype=float)
    for asset in range(values.shape[1]):
        result[period - 1 :, asset] = np.convolve(
            values[:, asset], weights[::-1] / weights.sum(), mode="valid"
        )
    return result


def hull_moving_average(log_price: np.ndarray, period: int) -> np.ndarray:
    """Trailing HMA of log price; it has no forward-looking samples."""
    half = weighted_moving_average(log_price, period // 2)
    full = weighted_moving_average(log_price, period)
    composite = 2.0 * half - full
    root = int(np.sqrt(period))
    result = np.full_like(log_price, np.nan)
    weights = np.arange(1.0, root + 1.0)
    for asset in range(log_price.shape[1]):
        valid = np.flatnonzero(np.isfinite(composite[:, asset]))
        if valid.size:
            first = int(valid[0])
            filtered = np.convolve(
                composite[first:, asset], weights[::-1] / weights.sum(), mode="valid"
            )
            result[first + root - 1 :, asset] = filtered
    return result


def preceding_vwap(price: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
    """VWAP of bars [t-window, t), deliberately excluding the decision bar."""
    numerator = np.vstack((np.zeros(price.shape[1]), np.cumsum(price * volume, axis=0)))
    denominator = np.vstack((np.zeros(price.shape[1]), np.cumsum(volume, axis=0)))
    result = np.full_like(price, np.nan)
    result[window:] = (
        (numerator[window:-1] - numerator[:-window - 1])
        / (denominator[window:-1] - denominator[:-window - 1])
    )
    return result


def preceding_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of values [t-window, t), so flow confirmation is also causal."""
    total = np.vstack((np.zeros(values.shape[1]), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan)
    result[window:] = (total[window:-1] - total[:-window - 1]) / window
    return result


def make_states(price: np.ndarray, volume: np.ndarray, flow: np.ndarray, config: dict) -> dict:
    """Build completed-bar trend permissions and the timing-only entry signal."""
    log_price = np.log(price)
    fast = hull_moving_average(log_price, config["fast_hma_bars"])
    slow = hull_moving_average(log_price, config["slow_hma_bars"])
    anchor = preceding_vwap(price, volume, VWAP_WINDOW)
    displacement = log_price - np.log(anchor)
    flow_mean = preceding_mean(flow, FLOW_WINDOW)
    trend_now = (
        (log_price > fast)
        & (log_price > slow)
        & (fast > np.roll(fast, REBALANCE_BARS, axis=0))
        & (slow > np.roll(slow, REBALANCE_BARS, axis=0))
    )
    trend_now[:REBALANCE_BARS] = False
    persistent_trend = trend_now.copy()
    for step in range(1, PERSISTENCE_STEPS):
        lagged = np.roll(trend_now, step * REBALANCE_BARS, axis=0)
        lagged[: step * REBALANCE_BARS] = False
        persistent_trend &= lagged

    threshold = config["pullback_bps"] / 10_000.0
    prior_minimum = np.full_like(displacement, np.nan)
    for index in range(PULLBACK_LOOKBACK, len(displacement)):
        prior_minimum[index] = np.min(displacement[index - PULLBACK_LOOKBACK : index], axis=0)
    recovered_pullback = (prior_minimum <= -threshold) & (displacement >= 0.0)
    flow_confirmation = (flow_mean >= FLOW_CONFIRMATION) & (displacement >= -threshold)
    entry = persistent_trend & (recovered_pullback | flow_confirmation)
    return {
        "persistent_trend": persistent_trend,
        "recovered_pullback": recovered_pullback,
        "flow_confirmation": flow_confirmation,
        "entry": entry,
    }


def max_drawdown(curve: list[float]) -> float:
    values = np.asarray(curve, dtype=float)
    running_peak = np.maximum.accumulate(values)
    return float(np.min(values / running_peak - 1.0))


def simulate_fold(price: np.ndarray, states: dict, start: int, end: int) -> dict:
    """Independently trade a fold from cash and force-close its final position.

    A decision at completed bar t executes at t+1.  The resulting target earns
    raw-VWAP returns until the next execution, never the return of its signal bar.
    """
    weights = np.zeros(price.shape[1], dtype=float)
    equity = 1.0
    curve = [equity]
    turnover = 0.0
    decision_rebalances = 0
    weight_change_events = 0
    entry_events = 0
    pullback_entries = 0
    flow_entries = 0
    decision = start
    execution = decision + 1

    while execution < end:
        decision_rebalances += 1
        eligible = states["entry"][decision]
        desired = np.zeros_like(weights)
        if np.any(eligible):
            desired[eligible] = 1.0 / int(np.sum(eligible))
            entry_events += int(np.sum(eligible))
            pullback_entries += int(np.sum(eligible & states["recovered_pullback"][decision]))
            flow_entries += int(np.sum(eligible & states["flow_confirmation"][decision]))

        trade_turnover = float(np.abs(desired - weights).sum())
        if trade_turnover > 1e-12:
            equity *= 1.0 - COST_RATE * trade_turnover
            turnover += trade_turnover
            weight_change_events += 1
        weights = desired

        next_execution = min(execution + REBALANCE_BARS, end)
        raw_vwap_return = price[next_execution] / price[execution] - 1.0
        equity *= 1.0 + float(np.dot(weights, raw_vwap_return))
        curve.append(equity)
        decision += REBALANCE_BARS
        execution = next_execution

    closing_turnover = float(np.abs(weights).sum())
    if closing_turnover > 1e-12:
        equity *= 1.0 - COST_RATE * closing_turnover
        turnover += closing_turnover
        weight_change_events += 1
        curve.append(equity)

    return {
        "return": float(equity - 1.0),
        "max_drawdown": max_drawdown(curve),
        "turnover": float(turnover),
        "turnover_cost": float(COST_RATE * turnover),
        "decision_rebalances": decision_rebalances,
        "weight_change_events": weight_change_events,
        "entry_asset_events": entry_events,
        "pullback_entry_asset_events": pullback_entries,
        "flow_confirmation_asset_events": flow_entries,
    }


def iso_timestamp(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_study() -> dict:
    timestamps, price, volume, flow = load()
    max_horizon = max(config["slow_hma_bars"] for config in CONFIGURATIONS)
    hma_warmup = max_horizon + int(np.sqrt(max_horizon)) - 2
    warmup = max(hma_warmup, VWAP_WINDOW + PULLBACK_LOOKBACK, FLOW_WINDOW) + (PERSISTENCE_STEPS - 1) * REBALANCE_BARS
    boundaries = np.linspace(warmup, len(timestamps) - 2, 4, dtype=int)
    folds = [
        {
            "fold": fold_number + 1,
            "start_index": int(boundaries[fold_number]),
            "end_index": int(boundaries[fold_number + 1]),
            "start_ts": int(timestamps[boundaries[fold_number]]),
            "end_ts": int(timestamps[boundaries[fold_number + 1]]),
            "start": iso_timestamp(int(timestamps[boundaries[fold_number]])),
            "end": iso_timestamp(int(timestamps[boundaries[fold_number + 1]])),
        }
        for fold_number in range(3)
    ]
    rows = []
    for config in CONFIGURATIONS:
        states = make_states(price, volume, flow, config)
        results = [simulate_fold(price, states, fold["start_index"], fold["end_index"]) for fold in folds]
        returns = [result["return"] for result in results]
        drawdowns = [result["max_drawdown"] for result in results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        rows.append(
            {
                "configuration": dict(config),
                "folds": results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "total_turnover": float(sum(result["turnover"] for result in results)),
                "total_decision_rebalances": int(sum(result["decision_rebalances"] for result in results)),
                "total_weight_change_events": int(sum(result["weight_change_events"] for result in results)),
                "accept": bool(accepted),
            }
        )
    accepted_names = [row["configuration"]["name"] for row in rows if row["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed every chronological fold after costs."
        if accepted_names
        else "REJECT: no fixed configuration had positive net return in all three chronological folds with worst-fold drawdown no deeper than 20%."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "bars": int(len(timestamps)),
            "start_ts": int(timestamps[0]),
            "end_ts": int(timestamps[-1]),
            "start": iso_timestamp(int(timestamps[0])),
            "end": iso_timestamp(int(timestamps[-1])),
        },
        "protocol": {
            "source": "Local Kraken raw trades via raw_vwap_model.load(), aggregated by that helper into five-minute raw-VWAP price, volume, and signed-volume flow observations.",
            "decision_timing": "At completed bar t, all HMA/VWAP/flow features use t or earlier completed bars only. Target weights execute at raw VWAP of t+1 and earn returns only from t+1 onward.",
            "hma_calculation": "Each HMA is the standard trailing WMA(sqrt(n)) of twice the trailing WMA(n/2) minus the trailing WMA(n), applied to log raw-VWAP price; all WMA windows end at the completed decision bar.",
            "flow_definition": "Five-minute flow is signed trade volume divided by total trade volume; confirmation is its preceding three-bar arithmetic mean.",
            "rebalance_minutes": BAR_MINUTES * REBALANCE_BARS,
            "cost_bps_per_turnover": COST_BPS_PER_TURNOVER,
            "trend_permission": "Price must exceed both log-price HMAs; both HMAs must have positive two-hour slope; this state must persist at the current and prior two two-hour decision points. No HMA crossover is calculated or used.",
            "entry_timing": "Permitted assets enter only after either a one-hour VWAP pullback of at least the fixed threshold recovers to the preceding one-hour VWAP, or 15-minute preceding signed flow is at least 0.10 while price remains within the threshold below VWAP.",
            "portfolio": "Long-only; equal-weight every permitted asset with an entry trigger at each rebalance, otherwise cash. HMA values are not ranks or timing scores.",
            "folds": 3,
            "selection": "All nine configurations and the acceptance rule were fixed before evaluation. No configuration is selected, fitted, or tuned on a holdout fold.",
            "acceptance_rule": "Accept a fixed configuration only if net return is positive in all three chronological folds and its worst fold maximum drawdown is no worse than -20% after 10 bps per unit of turnover, including forced close.",
        },
        "folds": folds,
        "rows": rows,
        "conclusion": conclusion,
    }


def markdown_report(study: dict) -> str:
    protocol = study["protocol"]
    lines = [
        "# HMA Trend-Pullback Study",
        "",
        "## Objective",
        "",
        "Test whether a multi-timeframe Hull moving-average (HMA) trend *state* can act only as a causal permission layer for raw-trade portfolio entries. This is not moving-average crossover research: no HMA-to-HMA relation, crossover, or HMA rank is calculated.",
        "",
        "## Fixed protocol and assumptions",
        "",
        f"- Universe: {', '.join(study['data']['assets'])}; local Kraken raw trades aggregated to five-minute raw-VWAP observations by `raw_vwap_model.load()`.",
        f"- Dataset: {study['data']['bars']} common five-minute bars from {study['data']['start']} through {study['data']['end']}.",
        f"- {protocol['decision_timing']}",
        f"- HMA calculation: {protocol['hma_calculation']}",
        f"- Flow definition: {protocol['flow_definition']}",
        f"- Rebalance cadence: {protocol['rebalance_minutes']} minutes. Turnover cost: {protocol['cost_bps_per_turnover']:.0f} bps for each unit of absolute weight change; entering from cash and each fold's forced exit are charged.",
        f"- Trend permission: {protocol['trend_permission']}",
        f"- Entry timing: {protocol['entry_timing']}",
        f"- Portfolio construction: {protocol['portfolio']}",
        f"- Evaluation: three contiguous chronological folds, each independently starts from cash. {protocol['selection']}",
        "",
        "## Fixed configurations",
        "",
        "| Configuration | Fast HMA | Slow HMA | Pullback threshold |",
        "|---|---:|---:|---:|",
    ]
    for row in study["rows"]:
        config = row["configuration"]
        lines.append(
            f"| {config['name']} | {config['fast_hma_bars'] * BAR_MINUTES // 60}h ({config['fast_hma_bars']} bars) | {config['slow_hma_bars'] * BAR_MINUTES // 60}h ({config['slow_hma_bars']} bars) | {config['pullback_bps']:.0f} bps |"
        )
    lines += ["", "## Chronological folds", "", "| Fold | Decision start | Forced-close bar |", "|---|---|---|"]
    for fold in study["folds"]:
        lines.append(f"| {fold['fold']} | {fold['start']} | {fold['end']} |")
    lines += [
        "",
        "## Results after turnover costs",
        "",
        "| Configuration | Fold 1 return / MDD | Fold 2 return / MDD | Fold 3 return / MDD | Mean return | Positive folds | Worst MDD | Turnover | Decisions | Weight changes | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in study["rows"]:
        fold_columns = " | ".join(
            f"{fold['return']:.2%} / {fold['max_drawdown']:.2%}" for fold in row["folds"]
        )
        lines.append(
            f"| {row['configuration']['name']} | {fold_columns} | {row['mean_return']:.2%} | {row['positive_folds']}/3 | {row['worst_fold_drawdown']:.2%} | {row['total_turnover']:.2f}x | {row['total_decision_rebalances']} | {row['total_weight_change_events']} | {'ACCEPT' if row['accept'] else 'REJECT'} |"
        )
    lines += [
        "",
        "## Acceptance rule",
        "",
        f"{protocol['acceptance_rule']}",
        "",
        f"**{study['conclusion']}**",
        "",
        "Turnover and rebalances are reported for every fixed configuration across all folds. Fold returns and drawdowns are net of the stated turnover costs; `entry_asset_events`, `pullback_entry_asset_events`, and `flow_confirmation_asset_events` in the companion JSON retain the entry-path audit trail.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    study = build_study()
    (HERE / "hma_pullback_study.json").write_text(json.dumps(study, indent=2) + "\n")
    (HERE / "HMA_PULLBACK_STUDY.md").write_text(markdown_report(study))
    print(json.dumps(study, indent=2))


if __name__ == "__main__":
    main()
