#!/usr/bin/env python3
"""Causal five-minute raw-VWAP dollar-neutral cross-sectional factor study.

Signals use only raw trades completed by decision bar t.  The resulting target
executes at the next bar's raw VWAP and earns the following bar's raw-VWAP
return, so no signal is executed in its own bar.  Model definitions and the
acceptance rule are fixed before folds are examined; there is no fitting.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

BAR_SECONDS = 300
FEE_BPS_PER_LEG = 5.0
FEE_RATE = FEE_BPS_PER_LEG / 10_000.0
MIN_HISTORY_BARS = 288  # 24 hours of completed five-minute bars.
MODEL_FAMILY = (
    {
        "name": "short_horizon_reversal",
        "return_12": -1.0,
        "return_48": 0.0,
        "vwap_12": -1.0,
        "vwap_48": 0.0,
        "flow_12": -0.5,
    },
    {
        "name": "trend_and_flow",
        "return_12": 0.0,
        "return_48": 1.0,
        "vwap_12": 0.0,
        "vwap_48": 1.0,
        "flow_12": 0.5,
    },
    {
        "name": "multi_timeframe_momentum",
        "return_12": 0.75,
        "return_48": 0.75,
        "vwap_12": 0.5,
        "vwap_48": 0.5,
        "flow_12": 0.25,
    },
)


def rolling_mean(values, window):
    """Trailing inclusive mean; index t contains observations through t."""
    result = np.full_like(values, np.nan, dtype=float)
    totals = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result[window - 1 :] = (totals[window:] - totals[:-window]) / window
    return result


def cross_sectional_z(values):
    """Standardize each timestamp across the four assets, never across time."""
    centered = values - np.mean(values, axis=1, keepdims=True)
    scale = np.std(values, axis=1, keepdims=True)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def make_components(price, flow):
    log_price = np.log(price)
    components = {}
    for horizon in (12, 48):
        returns = np.full_like(log_price, np.nan)
        returns[horizon:] = log_price[horizon:] - log_price[:-horizon]
        components[f"return_{horizon}"] = cross_sectional_z(returns)
        displacement = log_price - np.log(rolling_mean(price, horizon))
        components[f"vwap_{horizon}"] = cross_sectional_z(displacement)
    components["flow_12"] = cross_sectional_z(rolling_mean(flow, 12))
    return components


def targets(components, model):
    score = np.zeros_like(next(iter(components.values())))
    for key, coefficient in model.items():
        if key != "name":
            score += coefficient * components[key]
    score -= np.mean(score, axis=1, keepdims=True)
    gross = np.sum(np.abs(score), axis=1, keepdims=True)
    return np.divide(score, gross, out=np.zeros_like(score), where=gross > 0)


def max_drawdown(equity_curve):
    high_water = np.maximum.accumulate(equity_curve)
    return float(np.min(equity_curve / high_water - 1.0))


def simulate_fold(price, target, start, end):
    """Run one independent fold from flat, including its forced closing cost.

    At execution bar i, target[i - 1] (which was known when bar i began) is
    traded at bar i's raw VWAP.  It receives the i-to-i+1 raw-VWAP return.
    """
    equity = 1.0
    curve = [equity]
    weights = np.zeros(price.shape[1])
    cost_paid = 0.0
    turnover = 0.0
    rebalance_count = 0
    leg_trade_count = 0

    for execution_bar in range(start, end):
        desired = target[execution_bar - 1]
        change = desired - weights
        traded_notional = float(np.sum(np.abs(change)))
        if traded_notional > 1e-12:
            rebalance_count += 1
            leg_trade_count += int(np.count_nonzero(np.abs(change) > 1e-12))
            turnover += traded_notional
            fee = traded_notional * FEE_RATE
            cost_paid += equity * fee
            equity *= 1.0 - fee
        weights = desired
        raw_vwap_return = price[execution_bar + 1] / price[execution_bar] - 1.0
        equity *= 1.0 + float(np.dot(weights, raw_vwap_return))
        curve.append(equity)

    # Fold results are self-contained: close every remaining leg at its final VWAP.
    closing_notional = float(np.sum(np.abs(weights)))
    if closing_notional > 1e-12:
        rebalance_count += 1
        leg_trade_count += int(np.count_nonzero(np.abs(weights) > 1e-12))
        turnover += closing_notional
        closing_fee = closing_notional * FEE_RATE
        cost_paid += equity * closing_fee
        equity *= 1.0 - closing_fee
        curve.append(equity)

    curve = np.asarray(curve)
    return {
        "return": float(equity - 1.0),
        "max_drawdown": max_drawdown(curve),
        "turnover_gross_notional": float(turnover),
        "rebalance_count": rebalance_count,
        "leg_trade_count": leg_trade_count,
        "cost_paid_fraction_of_initial_equity": float(cost_paid),
        "cost_bps_of_initial_equity": float(cost_paid * 10_000.0),
    }


def iso_time(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def is_accepted(folds):
    returns = np.asarray([fold["return"] for fold in folds])
    # Fixed rule: no model is called valid unless every chronological test fold
    # is net profitable, so one favorable aggregate cannot mask instability.
    return bool(np.all(returns > 0.0) and np.median(returns) > 0.0)


def make_markdown(data):
    lines = [
        "# Raw-VWAP Market-Neutral Cross-Sectional Factor Study",
        "",
        "## Protocol",
        "",
        f"- Assets: {', '.join(data['assets'])}; five-minute bars built from local Kraken raw trades.",
        "- Portfolio: dollar neutral (weights sum to zero) and normalized to gross exposure of 1.0 at every rebalance.",
        "- Causality: features through completed bar $t$ produce a target executed at raw VWAP of $t+1$; that target earns the $t+1$ to $t+2$ return. There is no same-bar execution.",
        f"- Costs: {data['protocol']['fee_bps_per_leg']} bps per leg per unit notional traded. Each fold starts flat and pays a final liquidation cost.",
        "- Models were specified before evaluation and use no fitted parameters or fold-outcome selection. Folds are chronological, disjoint, and independently started flat.",
        "- Acceptance rule (fixed): a model is accepted only if all three net-return folds are positive (and therefore its median fold return is positive).",
        "",
        "## Results",
        "",
        "| Model | Fold | Period (UTC) | Net PnL | Max drawdown | Turnover | Rebalances | Leg trades | Costs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["models"]:
        for number, fold in enumerate(row["folds"], 1):
            lines.append(
                f"| {row['name']} | {number} | {fold['start_utc']} to {fold['end_utc']} | "
                f"{fold['return']:.2%} | {fold['max_drawdown']:.2%} | "
                f"{fold['turnover_gross_notional']:.2f}x | {fold['rebalance_count']} | "
                f"{fold['leg_trade_count']} | {fold['cost_bps_of_initial_equity']:.1f} bps |"
            )
        lines.append(
            f"| **{row['name']} conclusion** |  |  | mean {row['mean_return']:.2%} | "
            f"worst {row['worst_drawdown']:.2%} |  |  |  | "
            f"**{row['conclusion']}** |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            data["overall_conclusion"],
            "",
            "Costs are a raw-VWAP execution proxy: the study charges a fixed per-leg taker-like fee on every gross notional change, but does not claim that the next-bar VWAP fully captures queue position, spread, market impact, or fill risk.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    timestamps, price, _volume, flow = load()
    if len(timestamps) <= MIN_HISTORY_BARS + 4:
        raise RuntimeError("not enough common raw-VWAP bars for three causal folds")

    components = make_components(price, flow)
    # end is exclusive and simulation consumes execution_bar + 1, hence n - 1.
    edges = np.linspace(MIN_HISTORY_BARS + 1, len(timestamps) - 1, 4, dtype=int)
    if len(np.unique(edges)) != 4:
        raise RuntimeError("not enough bars for disjoint folds")
    fold_bounds = list(zip(edges[:-1], edges[1:]))

    models = []
    for specification in MODEL_FAMILY:
        target = targets(components, specification)
        folds = []
        for start, end in fold_bounds:
            metrics = simulate_fold(price, target, int(start), int(end))
            metrics.update(
                {
                    "start_bar_index": int(start),
                    "end_bar_index_exclusive": int(end),
                    "start_utc": iso_time(timestamps[start]),
                    "end_utc": iso_time(timestamps[end]),
                }
            )
            folds.append(metrics)
        accepted = is_accepted(folds)
        models.append(
            {
                "name": specification["name"],
                "signal_coefficients": {key: value for key, value in specification.items() if key != "name"},
                "folds": folds,
                "mean_return": float(np.mean([fold["return"] for fold in folds])),
                "median_return": float(np.median([fold["return"] for fold in folds])),
                "worst_drawdown": float(min(fold["max_drawdown"] for fold in folds)),
                "positive_folds": int(sum(fold["return"] > 0.0 for fold in folds)),
                "conclusion": "ACCEPT: stable across all chronological folds" if accepted else "REJECT: fails the all-fold stability rule",
            }
        )

    accepted_names = [model["name"] for model in models if model["conclusion"].startswith("ACCEPT")]
    overall = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed the pre-stated all-fold stability rule."
        if accepted_names
        else "REJECT: no fixed model achieved positive net PnL in every chronological fold after stated costs."
    )
    data = {
        "study": "five-minute raw-VWAP market-neutral cross-sectional factor experiment",
        "assets": list(ASSETS),
        "data": {
            "bar_count": int(len(timestamps)),
            "start_utc": iso_time(timestamps[0]),
            "end_utc": iso_time(timestamps[-1]),
            "source": "local Kraken raw trades via raw_vwap_model.load",
        },
        "protocol": {
            "bar_seconds": BAR_SECONDS,
            "history_before_first_fold_bars": MIN_HISTORY_BARS,
            "portfolio": "dollar neutral; cross-sectional score is demeaned and L1/gross normalized to 1.0",
            "execution": "signal through completed bar t; execute target at t+1 raw VWAP; receive t+1 to t+2 raw-VWAP return",
            "fee_bps_per_leg": FEE_BPS_PER_LEG,
            "cost_model": "fee applied to the absolute target-weight change of each leg, including opening and forced liquidation",
            "folds": "three chronological, disjoint folds; each is simulated independently from flat",
            "selection": "fixed family; no parameter fitting or fold-outcome model selection",
            "acceptance_rule": "all three folds must have positive net return",
        },
        "features": {
            "return_12": "one-hour raw-VWAP log return, cross-sectionally standardized",
            "return_48": "four-hour raw-VWAP log return, cross-sectionally standardized",
            "vwap_12": "one-hour trailing raw-VWAP displacement, cross-sectionally standardized",
            "vwap_48": "four-hour trailing raw-VWAP displacement, cross-sectionally standardized",
            "flow_12": "one-hour mean signed raw-trade volume imbalance, cross-sectionally standardized",
        },
        "models": models,
        "overall_conclusion": overall,
    }
    output_dir = Path(__file__).resolve().parent
    (output_dir / "neutral_factor_study.json").write_text(json.dumps(data, indent=2) + "\n")
    (output_dir / "NEUTRAL_FACTOR_STUDY.md").write_text(make_markdown(data))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
