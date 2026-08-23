#!/usr/bin/env python3
"""Causal multi-timeframe trend-ensemble study on local Kraken raw-trade bars."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

HERE = Path(__file__).resolve().parent
REBALANCE_BARS = 24  # Two hours of completed five-minute bars.
COST_BPS_PER_UNIT_TURNOVER = 10.0
FLOW_WINDOW = 12
VWAP_WINDOW = 24
VOLATILITY_WINDOW = 48
SLOPE_LAG = 3

# These are fixed research variants, not parameters selected from any fold.
CONFIGURATIONS = (
    {
        "name": "balanced_3_of_4",
        "hma_windows": [24, 144],
        "ewma_spans": [48, 288],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0005,
        "minimum_flow": 0.01,
        "minimum_score": 0.12,
        "switch_buffer": 0.10,
    },
    {
        "name": "slow_trend_3_of_4",
        "hma_windows": [48, 288],
        "ewma_spans": [96, 384],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0005,
        "minimum_flow": 0.01,
        "minimum_score": 0.10,
        "switch_buffer": 0.12,
    },
    {
        "name": "strict_4_of_4",
        "hma_windows": [24, 144],
        "ewma_spans": [48, 288],
        "minimum_trend_votes": 4,
        "minimum_displacement": 0.0010,
        "minimum_flow": 0.02,
        "minimum_score": 0.18,
        "switch_buffer": 0.08,
    },
    {
        "name": "fast_slow_consensus",
        "hma_windows": [12, 96],
        "ewma_spans": [24, 192],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0003,
        "minimum_flow": 0.015,
        "minimum_score": 0.14,
        "switch_buffer": 0.15,
    },
)


def weighted_moving_average(values, window):
    """Causal weighted moving average with linearly increasing recent weights."""
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    result = np.full_like(values, np.nan, dtype=float)
    for column in range(values.shape[1]):
        result[window - 1 :, column] = np.convolve(values[:, column], weights[::-1], mode="valid")
    return result


def hull_moving_average(log_price, window):
    """Causal HMA: WMA(2*WMA(n/2)-WMA(n), sqrt(n))."""
    half = weighted_moving_average(log_price, window // 2)
    full = weighted_moving_average(log_price, window)
    return weighted_moving_average(2.0 * half - full, int(np.sqrt(window)))


def trailing_sum(values, window):
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window - 1 :] = cumulative[window:] - cumulative[:-window]
    return result


def rolling_bar_volatility(log_price):
    """Standard deviation of completed five-minute log returns through each row."""
    returns = np.diff(log_price, axis=0)
    sums = trailing_sum(returns, VOLATILITY_WINDOW)
    squares = trailing_sum(returns * returns, VOLATILITY_WINDOW)
    variance = squares / VOLATILITY_WINDOW - (sums / VOLATILITY_WINDOW) ** 2
    output = np.full_like(log_price, np.nan, dtype=float)
    output[1:] = np.sqrt(np.maximum(variance, 1e-12))
    return output


def ewma(log_price, span):
    """Recursive EWMA whose value at row t contains no observation after t."""
    alpha = 2.0 / (span + 1.0)
    result = np.empty_like(log_price, dtype=float)
    result[0] = log_price[0]
    for row in range(1, len(log_price)):
        result[row] = alpha * log_price[row] + (1.0 - alpha) * result[row - 1]
    return result


def lagged_slope(series):
    output = np.full_like(series, np.nan, dtype=float)
    output[SLOPE_LAG:] = series[SLOPE_LAG:] - series[:-SLOPE_LAG]
    return output


def causal_features(price, volume, signed_imbalance):
    """Make completed-bar state. The decision at row t earns only t-to-t+1 return."""
    log_price = np.log(price)
    features = {"volatility": rolling_bar_volatility(log_price)}
    for window in sorted({window for config in CONFIGURATIONS for window in config["hma_windows"]}):
        features[f"hma_{window}"] = lagged_slope(hull_moving_average(log_price, window))
    for span in sorted({span for config in CONFIGURATIONS for span in config["ewma_spans"]}):
        features[f"ewma_{span}"] = lagged_slope(ewma(log_price, span))

    total_volume = trailing_sum(volume, VWAP_WINDOW)
    vwap = trailing_sum(price * volume, VWAP_WINDOW) / total_volume
    features["vwap_displacement"] = log_price - np.log(vwap)
    signed_volume = volume * signed_imbalance
    features["flow"] = trailing_sum(signed_volume, FLOW_WINDOW) / trailing_sum(volume, FLOW_WINDOW)
    return features


def bounded_signal(value, scale):
    """Map a normalized directional signal into [-1, 1] without ranking raw flow."""
    return np.tanh(value / np.maximum(scale, 1e-12))


def score_state(features, row, config):
    """Trend permission plus VWAP/flow trigger, all based on state through row."""
    volatility = features["volatility"][row]
    slope_scale = volatility * np.sqrt(SLOPE_LAG)
    displacement_scale = volatility * np.sqrt(VWAP_WINDOW)
    hma_fast = features[f"hma_{config['hma_windows'][0]}"][row]
    hma_slow = features[f"hma_{config['hma_windows'][1]}"][row]
    ewma_fast = features[f"ewma_{config['ewma_spans'][0]}"][row]
    ewma_slow = features[f"ewma_{config['ewma_spans'][1]}"][row]
    displacement = features["vwap_displacement"][row]
    flow = features["flow"][row]
    finite = np.isfinite(volatility) & np.isfinite(hma_fast) & np.isfinite(hma_slow) & np.isfinite(ewma_fast) & np.isfinite(ewma_slow) & np.isfinite(displacement) & np.isfinite(flow)

    trend_components = np.stack((
        bounded_signal(hma_fast, slope_scale),
        bounded_signal(hma_slow, slope_scale),
        bounded_signal(ewma_fast, slope_scale),
        bounded_signal(ewma_slow, slope_scale),
    ))
    trend_votes = (trend_components > 0.0).sum(axis=0)
    # Trend supplies 75% of ranking; VWAP/flow only confirm the permitted state.
    score = (
        0.1875 * trend_components.sum(axis=0)
        + 0.15 * bounded_signal(displacement, displacement_scale)
        + 0.10 * bounded_signal(flow, 0.05)
    )
    eligible = (
        finite
        & (trend_votes >= config["minimum_trend_votes"])
        & (displacement >= config["minimum_displacement"])
        & (flow >= config["minimum_flow"])
        & (score >= config["minimum_score"])
    )
    return score, eligible, trend_votes


def target_weights(features, row, config, current_asset):
    """Choose a trend-permitted asset or cash, retaining a valid holding unless improved."""
    score, eligible, _ = score_state(features, row, config)
    if not np.any(eligible):
        return np.zeros(len(ASSETS), dtype=float), -1
    challenger = int(np.argmax(np.where(eligible, score, -np.inf)))
    if current_asset >= 0 and eligible[current_asset]:
        chosen = current_asset if score[challenger] <= score[current_asset] + config["switch_buffer"] else challenger
    else:
        chosen = challenger
    weights = np.zeros(len(ASSETS), dtype=float)
    weights[chosen] = 1.0
    return weights, chosen


def simulate(price, features, start, end, config):
    """Rebalance every two hours after a completed bar; apply next-bar raw-VWAP returns."""
    weights = np.zeros(price.shape[1], dtype=float)
    current_asset = -1
    equity = 1.0
    curve = [equity]
    turnover_total = 0.0
    cost_paid = 0.0
    trade_count = 0
    rebalance_count = 0
    switch_count = 0

    for row in range(start, end):
        if (row - start) % REBALANCE_BARS == 0:
            target, target_asset = target_weights(features, row, config, current_asset)
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * COST_BPS_PER_UNIT_TURNOVER / 10_000.0
            equity *= 1.0 - cost
            turnover_total += turnover
            cost_paid += cost
            if turnover > 0.0:
                trade_count += 1
            if current_asset >= 0 and target_asset >= 0 and target_asset != current_asset:
                switch_count += 1
            weights, current_asset = target, target_asset
            rebalance_count += 1
        equity *= 1.0 + float((price[row + 1] / price[row] - 1.0) @ weights)
        curve.append(equity)

    curve = np.asarray(curve)
    drawdown = curve / np.maximum.accumulate(curve) - 1.0
    return {
        "return": float(equity - 1.0),
        "max_drawdown": float(drawdown.min()),
        "trade_count": int(trade_count),
        "asset_switches": int(switch_count),
        "rebalance_count": int(rebalance_count),
        "total_turnover": float(turnover_total),
        "estimated_cost_paid": float(cost_paid),
    }


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_report(timestamps, price, features):
    max_hma = max(max(config["hma_windows"]) for config in CONFIGURATIONS)
    max_ewma = max(max(config["ewma_spans"]) for config in CONFIGURATIONS)
    warmup = max(max_hma + int(np.sqrt(max_hma)) + SLOPE_LAG, max_ewma, VWAP_WINDOW, FLOW_WINDOW, VOLATILITY_WINDOW)
    boundaries = np.linspace(warmup, len(timestamps) - 1, 4, dtype=int)
    folds = []
    for index in range(3):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        folds.append({
            "fold": index + 1,
            "start_index": start,
            "end_index": end,
            "start_ts": int(timestamps[start]),
            "end_ts": int(timestamps[end]),
            "start": iso_timestamp(timestamps[start]),
            "end": iso_timestamp(timestamps[end]),
        })

    results = []
    for config in CONFIGURATIONS:
        fold_results = [simulate(price, features, fold["start_index"], fold["end_index"], config) for fold in folds]
        returns = [result["return"] for result in fold_results]
        drawdowns = [result["max_drawdown"] for result in fold_results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        results.append({
            "configuration": config,
            "folds": fold_results,
            "mean_return": float(np.mean(returns)),
            "positive_folds": int(sum(value > 0.0 for value in returns)),
            "worst_fold_drawdown": float(min(drawdowns)),
            "accept": bool(accepted),
        })

    accepted_names = [result["configuration"]["name"] for result in results if result["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed all fixed, net-of-cost chronological folds."
        if accepted_names
        else "REJECT: no fixed ensemble configuration was positive in every chronological fold with worst-fold drawdown no deeper than 20%."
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
            "source": "Local Kraken raw trades loaded by raw_vwap_model.load() and aggregated to five-minute price-VWAP bars.",
            "decision_timing": "At each two-hour rebalance, state is computed through the just-closed five-minute bar; the selected weight pays 10 bps per unit turnover then earns only the following bar's price-VWAP return.",
            "trend_permission": "Four trend votes are HMA fast/slow slopes and EWMA fast/slow slopes over log price. A candidate must meet its fixed minimum positive vote count before entry.",
            "entry_trigger": "A permitted trend also needs positive current 24-bar VWAP displacement and 12-bar signed aggressor-flow ratio. Neither raw flow nor an EMA crossover ranks assets alone.",
            "score": "Continuous score is 75% HMA/EWMA directional slope signals, 15% VWAP displacement, and 10% flow; signals are volatility-normalized and bounded with tanh.",
            "turnover_constraint": "One asset or cash only. Rebalance no faster than every 24 five-minute bars; retain an eligible asset unless a challenger exceeds its score by the configuration's fixed switch buffer.",
            "folds": "Three chronological, contiguous, disjoint return intervals after indicator warmup. Each fold starts from cash, so boundary trades do not leak prior-fold performance.",
            "cost_model": {
                "cost_bps_per_unit_turnover": COST_BPS_PER_UNIT_TURNOVER,
                "assumption": "10 bps per unit of one-way portfolio turnover as an all-in fee/spread/slippage proxy; market impact is not modeled.",
            },
            "model_selection": "All four configurations and thresholds were fixed before evaluation. There is no fitted model and no configuration was selected using a holdout fold.",
            "acceptance_rule": "Accept a fixed configuration only when all three net-of-cost chronological folds have positive return and none has maximum drawdown below -20%.",
        },
        "folds": folds,
        "results": results,
        "conclusion": conclusion,
    }


def markdown(report):
    lines = [
        "# Multi-Timeframe Trend Ensemble Study",
        "",
        "## Assumptions and Causal Protocol",
        "- **Data:** local Kraken BTC, ETH, SOL, and HYPE raw trades, aggregated by the existing loader to five-minute price-VWAP bars.",
        "- **Timing:** each decision uses only the just-completed bar and preceding history. A target is set every 24 bars (two hours), turnover cost is charged, and only the next five-minute price-VWAP return is earned.",
        "- **Trend permission:** HMA fast/slow and EWMA fast/slow log-price slopes supply four multi-timeframe votes. This is slope state, not an EMA crossover.",
        "- **Entry trigger:** a trend-permitted asset also requires positive 24-bar VWAP displacement and positive 12-bar signed aggressor-flow confirmation. Flow is never used as a standalone ranking signal.",
        "- **Ranking:** bounded, volatility-normalized continuous score: 75% HMA/EWMA slopes, 15% VWAP displacement, 10% flow. The score picks at most one long asset; otherwise the portfolio is cash.",
        "- **Turnover:** retain an eligible holding unless a challenger clears a fixed score buffer. This and the two-hour schedule constrain turnover.",
        "- **Costs:** 10 bps per unit of one-way turnover, an all-in fee/spread/slippage assumption; no market impact is modeled.",
        "- **Evaluation:** three chronological, contiguous, disjoint folds after warmup. Each fold resets to cash. All configurations were fixed before evaluation; no fold is used to tune or select a model.",
        "",
        "## Fixed Configurations",
        "",
        "| Configuration | HMA windows | EWMA spans | Trend votes | Min VWAP displacement | Min flow | Min score | Switch buffer |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        config = result["configuration"]
        lines.append(
            f"| {config['name']} | {config['hma_windows'][0]}/{config['hma_windows'][1]} | "
            f"{config['ewma_spans'][0]}/{config['ewma_spans'][1]} | {config['minimum_trend_votes']}/4 | "
            f"{config['minimum_displacement']:.2%} | {config['minimum_flow']:.2%} | "
            f"{config['minimum_score']:.2f} | {config['switch_buffer']:.2f} |"
        )
    lines += [
        "",
        "## Net-of-Cost Results",
        "",
        "| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Trades | Asset switches | Rebalances | Turnover | Estimated costs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        for fold, metrics in zip(report["folds"], result["folds"]):
            lines.append(
                f"| {result['configuration']['name']} | {fold['fold']} | {fold['start'][:10]} to {fold['end'][:10]} | "
                f"{metrics['return']:.2%} | {metrics['max_drawdown']:.2%} | {metrics['trade_count']} | "
                f"{metrics['asset_switches']} | {metrics['rebalance_count']} | {metrics['total_turnover']:.2f} | "
                f"{metrics['estimated_cost_paid']:.2%} |"
            )
    lines += [
        "",
        "## Acceptance Rule and Conclusion",
        "",
        "A configuration is accepted only if every one of its three net-of-cost chronological folds is positive and no fold's maximum drawdown is worse than 20%.",
        "",
        report["conclusion"],
        "",
    ]
    return "\n".join(lines)


def main():
    timestamps, price, volume, signed_imbalance = load()
    report = build_report(timestamps, price, causal_features(price, volume, signed_imbalance))
    (HERE / "trend_ensemble_study.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "TREND_ENSEMBLE_STUDY.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "configurations": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
