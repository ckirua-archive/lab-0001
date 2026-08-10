#!/usr/bin/env python3
"""Causal five-minute VWAP/flow portfolio experiment with toxicity-aware sizing."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

HERE = Path(__file__).resolve().parent
BAR_SECONDS = 300
REBALANCE_BARS = 12
FLOW_WINDOW = 12
VWAP_WINDOW = 12
VOLUME_BASELINE = 48
COST_BPS_PER_TURNOVER = 15.0

# Fixed before evaluation. Every rule is long-only and moves the remainder to cash.
CONFIGURATIONS = (
    {
        "name": "moderate_confirmation",
        "min_displacement": 0.0005,
        "min_flow": 0.03,
        "min_volume_surprise": 0.80,
        "volume_cap": 1.75,
        "max_toxicity": 0.55,
        "max_weight": 1.00,
    },
    {
        "name": "high_volume_confirmation",
        "min_displacement": 0.0005,
        "min_flow": 0.04,
        "min_volume_surprise": 1.00,
        "volume_cap": 2.00,
        "max_toxicity": 0.50,
        "max_weight": 1.00,
    },
    {
        "name": "low_toxicity_only",
        "min_displacement": 0.0005,
        "min_flow": 0.02,
        "min_volume_surprise": 0.80,
        "volume_cap": 1.50,
        "max_toxicity": 0.18,
        "max_weight": 1.00,
    },
    {
        "name": "small_toxicity_aware",
        "min_displacement": 0.0010,
        "min_flow": 0.05,
        "min_volume_surprise": 1.00,
        "volume_cap": 2.00,
        "max_toxicity": 0.35,
        "max_weight": 0.50,
    },
)


def trailing_sum(values, window):
    """Window sums ending at each row; unavailable until a complete window exists."""
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window - 1 :] = cumulative[window:] - cumulative[:-window]
    return result


def causal_states(price, volume, signed_imbalance):
    """Build states observable immediately after each five-minute bar closes."""
    signed_volume = volume * signed_imbalance
    flow_volume = trailing_sum(signed_volume, FLOW_WINDOW)
    total_flow_volume = trailing_sum(volume, FLOW_WINDOW)
    flow_ratio = flow_volume / total_flow_volume

    # The VWAP anchor contains only bars before the decision bar, not its price.
    price_volume = price * volume
    prior_pv = trailing_sum(price_volume, VWAP_WINDOW)
    prior_volume = trailing_sum(volume, VWAP_WINDOW)
    anchor = np.full_like(price, np.nan, dtype=float)
    anchor[VWAP_WINDOW:] = prior_pv[VWAP_WINDOW - 1 : -1] / prior_volume[VWAP_WINDOW - 1 : -1]
    displacement = np.log(price / anchor)

    baseline_volume = np.full_like(volume, np.nan, dtype=float)
    trailing_volume = trailing_sum(volume, VOLUME_BASELINE)
    baseline_volume[VOLUME_BASELINE:] = trailing_volume[VOLUME_BASELINE - 1 : -1] / VOLUME_BASELINE
    volume_surprise = volume / baseline_volume

    # High one-sided signed flow during unusual volume is an adverse-selection proxy.
    toxicity = np.abs(flow_ratio) * np.maximum(volume_surprise, 1.0)
    return {
        "displacement": displacement,
        "flow_ratio": flow_ratio,
        "volume_surprise": volume_surprise,
        "toxicity": toxicity,
    }


def target_weights(states, row, config):
    """Select one price/flow-confirmed asset and size it by causal flow-volume conviction."""
    displacement = states["displacement"][row]
    flow_ratio = states["flow_ratio"][row]
    volume_surprise = states["volume_surprise"][row]
    toxicity = states["toxicity"][row]
    finite = np.isfinite(displacement) & np.isfinite(flow_ratio) & np.isfinite(volume_surprise) & np.isfinite(toxicity)
    eligible = (
        finite
        & (displacement >= config["min_displacement"])
        & (flow_ratio >= config["min_flow"])
        & (volume_surprise >= config["min_volume_surprise"])
        & (toxicity <= config["max_toxicity"])
    )
    weights = np.zeros(len(ASSETS), dtype=float)
    if not np.any(eligible):
        return weights

    flow_strength = np.clip((flow_ratio - config["min_flow"]) / (0.25 - config["min_flow"]), 0.0, 1.0)
    volume_strength = np.clip(
        (volume_surprise - config["min_volume_surprise"])
        / (config["volume_cap"] - config["min_volume_surprise"]),
        0.0,
        1.0,
    )
    conviction = flow_strength * volume_strength
    # Selection is by VWAP displacement after state gates, not by raw flow alone.
    score = np.where(eligible, displacement * (0.5 + 0.5 * conviction), -np.inf)
    choice = int(np.argmax(score))
    weights[choice] = config["max_weight"] * conviction[choice]
    return weights


def simulate(price, states, start, end, config):
    """Trade after a bar closes, then earn the following bar's raw-VWAP return."""
    weights = np.zeros(price.shape[1], dtype=float)
    equity = 1.0
    curve = [equity]
    turnover_total = 0.0
    cost_paid = 0.0
    trade_count = 0
    rebalance_count = 0

    for row in range(start, end):
        if (row - start) % REBALANCE_BARS == 0:
            target = target_weights(states, row, config)
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * COST_BPS_PER_TURNOVER / 10_000.0
            equity *= 1.0 - cost
            cost_paid += cost
            turnover_total += turnover
            if turnover > 0.0:
                trade_count += 1
            rebalance_count += 1
            weights = target
        next_return = price[row + 1] / price[row] - 1.0
        equity *= 1.0 + float(next_return @ weights)
        curve.append(equity)

    curve_array = np.asarray(curve)
    drawdown = curve_array / np.maximum.accumulate(curve_array) - 1.0
    return {
        "return": float(equity - 1.0),
        "max_drawdown": float(drawdown.min()),
        "trade_count": int(trade_count),
        "rebalance_count": int(rebalance_count),
        "total_turnover": float(turnover_total),
        "estimated_cost_paid": float(cost_paid),
    }


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_report(timestamps, price, states):
    warmup = max(FLOW_WINDOW, VWAP_WINDOW, VOLUME_BASELINE)
    boundaries = np.linspace(warmup, len(timestamps) - 1, 4, dtype=int)
    folds = [
        {
            "fold": index + 1,
            "start_index": int(boundaries[index]),
            "end_index": int(boundaries[index + 1]),
            "start_ts": int(timestamps[boundaries[index]]),
            "end_ts": int(timestamps[boundaries[index + 1]]),
            "start": iso_timestamp(timestamps[boundaries[index]]),
            "end": iso_timestamp(timestamps[boundaries[index + 1]]),
        }
        for index in range(3)
    ]
    rows = []
    for config in CONFIGURATIONS:
        results = [simulate(price, states, fold["start_index"], fold["end_index"], config) for fold in folds]
        returns = [result["return"] for result in results]
        drawdowns = [result["max_drawdown"] for result in results]
        accepted = all(value > 0.0 for value in returns) and max(drawdowns) <= 0.0 and min(drawdowns) >= -0.20
        rows.append(
            {
                "configuration": dict(config),
                "folds": results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "accept": bool(accepted),
            }
        )

    accepted_names = [row["configuration"]["name"] for row in rows if row["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed all three chronological folds after costs."
        if accepted_names
        else "REJECT: no configuration delivered positive net returns in every chronological fold with worst-fold drawdown no deeper than 20%."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "bars": int(len(timestamps)),
            "start_ts": int(timestamps[0]),
            "end_ts": int(timestamps[-1]),
            "start": iso_timestamp(timestamps[0]),
            "end": iso_timestamp(timestamps[-1]),
        },
        "protocol": {
            "source": "Local Kraken raw trades via raw_vwap_model.load(), aggregated to five-minute price VWAP bars.",
            "decision_timing": "At each hourly rebalance, features use the just-closed bar and historical bars only; the target then receives the next five-minute VWAP return.",
            "features": {
                "price_vwap_displacement": "log(decision-bar VWAP / prior 12-bar volume-weighted VWAP); anchor excludes the decision bar.",
                "signed_aggressor_flow": "12-bar signed aggressor volume divided by 12-bar total volume, including the just-closed decision bar.",
                "volume_surprise": "decision-bar volume divided by mean volume of the preceding 48 bars; baseline excludes the decision bar.",
                "toxicity_proxy": "abs(12-bar signed flow ratio) multiplied by max(volume surprise, 1); high one-sided flow on unusual volume suppresses entries.",
            },
            "portfolio_rule": "Long at most one asset or cash. Eligibility requires positive VWAP displacement plus signed-flow, volume-surprise, and toxicity gates; position size is flow-strength times volume-strength, capped per configuration.",
            "folds": "Three chronological, contiguous and disjoint return intervals after a 48-bar feature warmup. Positions reset to cash at each fold boundary.",
            "cost_model": {
                "cost_bps_per_unit_turnover": float(COST_BPS_PER_TURNOVER),
                "assumption": "15 bps per unit of one-way portfolio turnover, an all-in fee/spread/slippage proxy. No market impact is modeled.",
            },
            "acceptance_rule": "A configuration is accepted only if every one of three net-of-cost folds is positive and no fold has drawdown below -20%.",
        },
        "folds": folds,
        "results": rows,
        "conclusion": conclusion,
    }


def markdown(report):
    lines = [
        "# Flow Toxicity Study",
        "",
        "## Protocol",
        "- Source: local Kraken raw trades aggregated to five-minute **price VWAP** bars for BTC, ETH, SOL, and HYPE.",
        "- Decision timing: each hourly rebalance observes the just-closed bar and causal history only, trades at that decision boundary, then earns the following five-minute VWAP return.",
        "- State: a price-VWAP displacement is confirmed by 12-bar signed aggressor flow and current volume surprise. Toxicity is `abs(flow ratio) × max(volume surprise, 1)`; high one-sided flow during unusual volume suppresses entries.",
        "- Portfolio: long at most one eligible asset or cash. The selected position is sized by flow strength times volume strength, so flow/volume state both gates and sizes entries rather than merely ranking a raw flow value.",
        "- Costs: 15 bps per unit of one-way turnover as an all-in fee/spread/slippage proxy; market impact is not modeled.",
        "- Evaluation: three chronological, contiguous, disjoint return folds after a 48-bar warmup; positions reset to cash at fold boundaries.",
        "",
        "## Fixed Configurations",
        "",
        "| Configuration | Min VWAP displacement | Min signed flow | Min volume surprise | Max toxicity | Max weight |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["results"]:
        config = row["configuration"]
        lines.append(
            f"| {config['name']} | {config['min_displacement']:.2%} | {config['min_flow']:.2%} | "
            f"{config['min_volume_surprise']:.2f}x | {config['max_toxicity']:.2f} | {config['max_weight']:.0%} |"
        )
    lines += [
        "",
        "## Net-of-Cost Results",
        "",
        "| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Trades | Rebalances | Total turnover | Estimated costs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["results"]:
        for fold, result in zip(report["folds"], row["folds"]):
            lines.append(
                f"| {row['configuration']['name']} | {fold['fold']} | {fold['start'][:10]} to {fold['end'][:10]} | "
                f"{result['return']:.2%} | {result['max_drawdown']:.2%} | {result['trade_count']} | "
                f"{result['rebalance_count']} | {result['total_turnover']:.2f} | {result['estimated_cost_paid']:.2%} |"
            )
    lines += [
        "",
        "## Conclusion",
        "",
        report["conclusion"],
        "",
        "Acceptance requires every net-of-cost chronological fold to be positive and no fold drawdown to exceed 20%. This is a fixed-rule experiment, not evidence of a deployable strategy beyond these folds.",
        "",
    ]
    return "\n".join(lines)


def main():
    timestamps, price, volume, signed_imbalance = load()
    report = build_report(timestamps, price, causal_states(price, volume, signed_imbalance))
    (HERE / "flow_toxicity_study.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "FLOW_TOXICITY_STUDY.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "configurations": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
