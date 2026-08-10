#!/usr/bin/env python3
"""Causal five-minute EWMA-slope trend portfolio with flow/VWAP entry confirmation."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

HERE = Path(__file__).resolve().parent
BAR_SECONDS = 300
REBALANCE_BARS = 24  # Two hours.
FLOW_WINDOW = 12
VWAP_WINDOW = 24
VOLATILITY_WINDOW = 48
EWMA_SPANS = (12, 48, 144)  # 1h, 4h, and 12h at five-minute frequency.
SLOPE_LAGS = (6, 24, 72)  # Half of each EWMA horizon.
WARMUP_BARS = 144
COST_BPS_PER_TURNOVER = 10.0

# These configurations are fixed before evaluating any fold.  They are not
# selected or retuned using an earlier fold or a held-out fold.
CONFIGURATIONS = (
    {
        "name": "broad_trend_confirmation",
        "min_trend_strength_per_bar": 0.00000,
        "min_vwap_displacement": 0.00020,
        "min_signed_flow": 0.015,
        "max_bar_volatility": 0.025,
        "target_bar_volatility": 0.007,
        "max_weight": 1.00,
        "min_trend_breadth": 2,
    },
    {
        "name": "moderate_trend_confirmation",
        "min_trend_strength_per_bar": 0.000015,
        "min_vwap_displacement": 0.00050,
        "min_signed_flow": 0.030,
        "max_bar_volatility": 0.020,
        "target_bar_volatility": 0.005,
        "max_weight": 1.00,
        "min_trend_breadth": 2,
    },
    {
        "name": "selective_low_volatility_trend",
        "min_trend_strength_per_bar": 0.000030,
        "min_vwap_displacement": 0.00080,
        "min_signed_flow": 0.040,
        "max_bar_volatility": 0.012,
        "target_bar_volatility": 0.004,
        "max_weight": 0.75,
        "min_trend_breadth": 3,
    },
)


def trailing_sum(values, window):
    """Window sums ending at each row, with NaN before a complete window."""
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window - 1 :] = cumulative[window:] - cumulative[:-window]
    return result


def rolling_std(returns, window):
    """Causal standard deviation of completed five-minute log returns."""
    result = np.full_like(returns, np.nan, dtype=float)
    for row in range(window, len(returns)):
        result[row] = np.std(returns[row - window + 1 : row + 1], axis=0)
    return result


def ewma(values, span):
    """Recursive EWMA using observations through the current completed bar."""
    output = np.empty_like(values, dtype=float)
    output[0] = values[0]
    alpha = 2.0 / (span + 1.0)
    for row in range(1, len(values)):
        output[row] = alpha * values[row] + (1.0 - alpha) * output[row - 1]
    return output


def causal_states(price, volume, signed_imbalance):
    """Return features known immediately after each five-minute bar closes."""
    log_price = np.log(price)
    moving_averages = [ewma(price, span) for span in EWMA_SPANS]
    slopes = []
    for average, lag in zip(moving_averages, SLOPE_LAGS):
        slope = np.full_like(price, np.nan, dtype=float)
        slope[lag:] = np.log(average[lag:] / average[:-lag]) / lag
        slopes.append(slope)
    trend_strength = np.average(np.stack(slopes, axis=2), axis=2, weights=(0.50, 0.30, 0.20))
    trend_positive = np.all(np.stack(slopes, axis=2) > 0.0, axis=2)

    signed_volume = volume * signed_imbalance
    flow_ratio = trailing_sum(signed_volume, FLOW_WINDOW) / trailing_sum(volume, FLOW_WINDOW)

    # The VWAP reference excludes the just-closed decision bar.  This is more
    # conservative than necessary at a post-close decision, and prevents any
    # ambiguity about using contemporaneous price in both sides of the trigger.
    prior_price_volume = trailing_sum(price * volume, VWAP_WINDOW)
    prior_volume = trailing_sum(volume, VWAP_WINDOW)
    vwap_anchor = np.full_like(price, np.nan, dtype=float)
    vwap_anchor[VWAP_WINDOW:] = (
        prior_price_volume[VWAP_WINDOW - 1 : -1] / prior_volume[VWAP_WINDOW - 1 : -1]
    )
    vwap_displacement = np.log(price / vwap_anchor)

    log_return = np.full_like(log_price, np.nan, dtype=float)
    log_return[1:] = log_price[1:] - log_price[:-1]
    volatility = rolling_std(log_return[1:], VOLATILITY_WINDOW)
    volatility = np.vstack((np.full((1, price.shape[1]), np.nan), volatility))

    return {
        "trend_strength": trend_strength,
        "trend_positive": trend_positive,
        "fast_ewma_slope_per_bar": slopes[0],
        "medium_ewma_slope_per_bar": slopes[1],
        "slow_ewma_slope_per_bar": slopes[2],
        "vwap_displacement": vwap_displacement,
        "signed_flow_ratio": flow_ratio,
        "volatility": volatility,
    }


def target_weights(states, row, config):
    """Choose a trend-led long position, or cash under risk-off/failed entry state."""
    trend_positive = states["trend_positive"][row]
    trend_strength = states["trend_strength"][row]
    displacement = states["vwap_displacement"][row]
    flow = states["signed_flow_ratio"][row]
    volatility = states["volatility"][row]
    finite_trend = np.isfinite(trend_strength) & np.isfinite(volatility)

    # Broad deterioration is a portfolio-level risk-off state, independent of
    # the individual entry confirmation.  The target is all cash in this case.
    if int(np.sum(finite_trend & trend_positive)) < config["min_trend_breadth"]:
        return np.zeros(len(ASSETS), dtype=float), True, 0

    eligible = (
        finite_trend
        & np.isfinite(displacement)
        & np.isfinite(flow)
        & trend_positive
        & (trend_strength >= config["min_trend_strength_per_bar"])
        & (displacement >= config["min_vwap_displacement"])
        & (flow >= config["min_signed_flow"])
        & (volatility <= config["max_bar_volatility"])
        & (volatility > 0.0)
    )
    if not np.any(eligible):
        return np.zeros(len(ASSETS), dtype=float), False, 0

    # Trend strength selects the asset. Flow and VWAP merely confirm an entry;
    # neither raw flow nor its magnitude ranks an otherwise eligible asset.
    score = np.where(eligible, trend_strength / volatility, -np.inf)
    choice = int(np.argmax(score))
    weight = min(config["max_weight"], config["target_bar_volatility"] / volatility[choice])
    weights = np.zeros(len(ASSETS), dtype=float)
    weights[choice] = weight
    return weights, False, int(np.sum(eligible))


def simulate(price, states, start, end, config):
    """Trade after bar close and earn only subsequent five-minute VWAP returns."""
    weights = np.zeros(price.shape[1], dtype=float)
    equity = 1.0
    curve = [equity]
    turnover_total = 0.0
    terminal_turnover = 0.0
    cost_paid = 0.0
    trade_count = 0
    rebalance_count = 0
    risk_off_rebalances = 0
    eligible_rebalances = 0
    invested_weight_sum = 0.0

    for row in range(start, end):
        if (row - start) % REBALANCE_BARS == 0:
            target, risk_off, eligible_count = target_weights(states, row, config)
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * COST_BPS_PER_TURNOVER / 10_000.0
            equity *= 1.0 - cost
            cost_paid += cost
            turnover_total += turnover
            if turnover > 0.0:
                trade_count += 1
            rebalance_count += 1
            risk_off_rebalances += int(risk_off)
            eligible_rebalances += int(eligible_count > 0)
            weights = target
        invested_weight_sum += float(weights.sum())
        next_return = price[row + 1] / price[row] - 1.0
        equity *= 1.0 + float(next_return @ weights)
        curve.append(equity)

    # Charge the close-to-cash transaction so fold results are independently
    # realizable and fold-boundary cash resets cannot hide an exit cost.
    terminal_turnover = float(np.abs(weights).sum())
    terminal_cost = terminal_turnover * COST_BPS_PER_TURNOVER / 10_000.0
    equity *= 1.0 - terminal_cost
    cost_paid += terminal_cost
    turnover_total += terminal_turnover
    if terminal_turnover > 0.0:
        trade_count += 1
    curve[-1] = equity
    curve_array = np.asarray(curve)
    drawdown = curve_array / np.maximum.accumulate(curve_array) - 1.0
    return {
        "return": float(equity - 1.0),
        "max_drawdown": float(drawdown.min()),
        "trade_count": int(trade_count),
        "rebalance_count": int(rebalance_count),
        "risk_off_rebalance_count": int(risk_off_rebalances),
        "entry_eligible_rebalance_count": int(eligible_rebalances),
        "mean_invested_weight": float(invested_weight_sum / (end - start)),
        "total_turnover": float(turnover_total),
        "terminal_turnover": float(terminal_turnover),
        "estimated_cost_paid": float(cost_paid),
    }


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_report(timestamps, price, states):
    boundaries = np.linspace(WARMUP_BARS, len(timestamps) - 1, 4, dtype=int)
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
    results = []
    for config in CONFIGURATIONS:
        fold_results = [simulate(price, states, fold["start_index"], fold["end_index"], config) for fold in folds]
        returns = [result["return"] for result in fold_results]
        drawdowns = [result["max_drawdown"] for result in fold_results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        results.append(
            {
                "configuration": dict(config),
                "folds": fold_results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "accept": bool(accepted),
            }
        )

    accepted_names = [item["configuration"]["name"] for item in results if item["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed every fixed chronological fold after costs."
        if accepted_names
        else "REJECT: no fixed configuration achieved positive net return in all three chronological folds with worst-fold drawdown no deeper than 20%."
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
            "source": "Local Kraken raw trades via raw_vwap_model.load(), aggregated to five-minute price-VWAP bars.",
            "decision_timing": "At each two-hour rebalance, indicators use the just-closed five-minute bar and prior bars only. The resulting target earns returns from the following five-minute bar onward.",
            "trend_state": "Three independent EWMA slopes: 12-bar EWMA over 6 bars, 48-bar EWMA over 24 bars, and 144-bar EWMA over 72 bars. All slopes must be positive; their fixed 50%/30%/20% weighted per-bar log slopes measure strength. This does not use an EMA crossover condition.",
            "entry_confirmation": "An already-positive trend may enter only when signed aggressor-volume imbalance over the completed 12-bar window is positive enough and price is above a prior 24-bar volume-weighted VWAP anchor. Flow and VWAP gate entries but do not rank candidates.",
            "risk_control": "Cash when trend breadth falls below the fixed configuration threshold or no asset passes the gates. Eligible weights scale inversely with completed 48-bar realized volatility, are capped, and assets over the fixed volatility ceiling are ineligible.",
            "portfolio_rule": "Long only one asset selected by volatility-adjusted EWMA trend strength, or hold cash. Every fold starts and ends in cash.",
            "folds": "Three chronological, contiguous, disjoint return intervals after a 144-bar warmup. Configurations were fixed before all folds; no fold is used for selection or tuning.",
            "cost_model": {
                "cost_bps_per_unit_turnover": float(COST_BPS_PER_TURNOVER),
                "assumption": "10 bps per unit of one-way turnover, including the terminal fold liquidation, as an all-in fee/spread/slippage proxy. Market impact is not modeled.",
            },
            "acceptance_rule": "Accept a fixed configuration only when all three net-of-cost chronological folds have positive return and no fold's maximum drawdown is below -20%.",
        },
        "folds": folds,
        "results": results,
        "conclusion": conclusion,
    }


def markdown(report):
    lines = [
        "# EWMA Flow Trend Study",
        "",
        "## Protocol and Assumptions",
        "- **Data:** local Kraken BTC, ETH, SOL, and HYPE raw trades, aligned and aggregated to five-minute price-VWAP bars through `raw_vwap_model.load()`.",
        "- **Timing:** each decision happens after a completed five-minute bar, only every 24 bars (two hours). It trades at that boundary and receives only following-bar returns. All states are causal; the VWAP anchor deliberately excludes the just-closed bar.",
        "- **Trend state:** direction requires positive slopes for a 12-bar EWMA measured over 6 bars, 48-bar EWMA over 24 bars, and 144-bar EWMA over 72 bars. Strength is their fixed 50%/30%/20% weighted per-bar log slope. This is a multi-horizon slope state, **not an EMA crossover**.",
        "- **Entry confirmation:** signed 12-bar aggressor-volume imbalance and positive displacement from a prior 24-bar VWAP must both pass the configuration gate. They only permit entries in an established trend; selection is by volatility-adjusted trend strength, never raw flow ranking.",
        "- **Risk-off and sizing:** hold cash when fewer than the configured number of assets have positive multi-horizon trend direction, or when no asset passes all gates. A 48-bar completed-return volatility ceiling filters entries; weight is `min(max weight, target volatility / realized volatility)`.",
        "- **Costs:** 10 bps per unit of one-way turnover, including a terminal cash liquidation for each independently realizable fold. This proxies fees, spread, and slippage; market impact is not modeled.",
        "- **Evaluation:** three chronological, contiguous and disjoint return folds after a 144-bar (12-hour) indicator warmup. Positions reset to cash at fold boundaries. Every configuration below was fixed before evaluation; no holdout or fold is used for model selection.",
        "",
        "## Fixed Configurations",
        "",
        "| Configuration | Min trend / bar | Min VWAP displacement | Min signed flow | Max 5m vol | Target 5m vol | Max weight | Trend breadth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        config = item["configuration"]
        lines.append(
            f"| {config['name']} | {config['min_trend_strength_per_bar']:.3%} | {config['min_vwap_displacement']:.3%} | "
            f"{config['min_signed_flow']:.2%} | {config['max_bar_volatility']:.2%} | {config['target_bar_volatility']:.2%} | "
            f"{config['max_weight']:.0%} | {config['min_trend_breadth']} |"
        )
    lines += [
        "",
        "## Net-of-Cost Fold Results",
        "",
        "| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Turnover | Terminal turnover | Trades | Rebalances | Risk-off rebalances | Entry-eligible rebalances | Mean invested weight | Estimated costs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        for fold, result in zip(report["folds"], item["folds"]):
            lines.append(
                f"| {item['configuration']['name']} | {fold['fold']} | {fold['start'][:10]} to {fold['end'][:10]} | "
                f"{result['return']:.2%} | {result['max_drawdown']:.2%} | {result['total_turnover']:.2f} | "
                f"{result['terminal_turnover']:.2f} | {result['trade_count']} | {result['rebalance_count']} | "
                f"{result['risk_off_rebalance_count']} | {result['entry_eligible_rebalance_count']} | "
                f"{result['mean_invested_weight']:.1%} | {result['estimated_cost_paid']:.2%} |"
            )
    lines += [
        "",
        "## Acceptance Rule and Result",
        "",
        "A fixed configuration is accepted only if all three net-of-cost chronological folds are positive **and** no fold has maximum drawdown below -20%.",
        "",
        report["conclusion"],
        "",
        "This fixed-rule backtest is evidence only for these historical folds, not a claim of deployable performance.",
        "",
    ]
    return "\n".join(lines)


def main():
    timestamps, price, volume, signed_imbalance = load()
    report = build_report(timestamps, price, causal_states(price, volume, signed_imbalance))
    (HERE / "ewma_flow_trend_study.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "EWMA_FLOW_TREND_STUDY.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "configurations": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
