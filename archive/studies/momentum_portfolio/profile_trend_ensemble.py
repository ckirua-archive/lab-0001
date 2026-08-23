#!/usr/bin/env python3
"""Causal 300-tick volume-profile and multi-timeframe momentum ensemble."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SQ_ROOT = ROOT / "stink-quoter"
if str(SQ_ROOT) not in sys.path:
    sys.path.insert(0, str(SQ_ROOT))

from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import profile_from_info_bars

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
FIVE_MINUTES = 300
TICK_BAR_TRADES = 300
PROFILE_LOOKBACK = 96
PROFILE_ATR_LOOKBACK = 48
PROFILE_BIN_ATR_MULTIPLE = 0.35
PROFILE_BIN_PRICE_FLOOR = 0.0005
PROFILE_TOP_HVN = 5
REBALANCE_BARS = 24
COST_BPS_PER_UNIT_TURNOVER = 10.0
FLOW_WINDOW = 12
VWAP_WINDOW = 24
VOLATILITY_WINDOW = 48
SLOPE_LAG = 3

# Fixed before fold evaluation. Profile weights sum to 20%; trend slopes retain 60%.
CONFIGURATIONS = (
    {
        "name": "balanced_profile_vote",
        "hma_windows": [24, 144],
        "ewma_spans": [48, 288],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0003,
        "minimum_flow": 0.005,
        "minimum_score": 0.10,
        "minimum_profile_composite": -0.30,
        "minimum_hvn_acceptance": 0.00,
        "minimum_lvn_distance_bins": -3.0,
        "profile_weights": {"hvn_state": 0.08, "lvn_state": 0.06, "location": 0.06},
        "switch_buffer": 0.10,
    },
    {
        "name": "hvn_acceptance_tilt",
        "hma_windows": [24, 144],
        "ewma_spans": [48, 288],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0003,
        "minimum_flow": 0.005,
        "minimum_score": 0.11,
        "minimum_profile_composite": -0.15,
        "minimum_hvn_acceptance": 0.12,
        "minimum_lvn_distance_bins": -3.0,
        "profile_weights": {"hvn_state": 0.14, "lvn_state": 0.03, "location": 0.03},
        "switch_buffer": 0.12,
    },
    {
        "name": "lvn_fill_support",
        "hma_windows": [24, 144],
        "ewma_spans": [48, 288],
        "minimum_trend_votes": 3,
        "minimum_displacement": 0.0005,
        "minimum_flow": 0.010,
        "minimum_score": 0.12,
        "minimum_profile_composite": -0.10,
        "minimum_hvn_acceptance": 0.00,
        "minimum_lvn_distance_bins": -0.25,
        "profile_weights": {"hvn_state": 0.05, "lvn_state": 0.10, "location": 0.05},
        "switch_buffer": 0.12,
    },
    {
        "name": "strict_profile_consensus",
        "hma_windows": [48, 288],
        "ewma_spans": [96, 384],
        "minimum_trend_votes": 4,
        "minimum_displacement": 0.0005,
        "minimum_flow": 0.010,
        "minimum_score": 0.14,
        "minimum_profile_composite": -0.05,
        "minimum_hvn_acceptance": 0.05,
        "minimum_lvn_distance_bins": -1.0,
        "profile_weights": {"hvn_state": 0.08, "lvn_state": 0.06, "location": 0.06},
        "switch_buffer": 0.15,
    },
)

# Each profile variant has a fixed matched benchmark: identical momentum,
# VWAP/flow thresholds, score floor, horizons, and switching buffer, but zero
# profile weight and no profile gate.
CONTROL_CONFIGURATIONS = tuple(
    {
        "name": f"{config['name']}_no_profile_control",
        "hma_windows": config["hma_windows"],
        "ewma_spans": config["ewma_spans"],
        "minimum_trend_votes": config["minimum_trend_votes"],
        "minimum_displacement": config["minimum_displacement"],
        "minimum_flow": config["minimum_flow"],
        "minimum_score": config["minimum_score"],
        "profile_weights": {"hvn_state": 0.0, "lvn_state": 0.0, "location": 0.0},
        "switch_buffer": config["switch_buffer"],
    }
    for config in CONFIGURATIONS
)


def five_minute_bars(trades):
    bucket = (np.asarray(trades.ts, dtype=np.float64) // FIVE_MINUTES).astype(np.int64) * FIVE_MINUTES
    timestamps, starts = np.unique(bucket, return_index=True)
    volume = np.add.reduceat(np.asarray(trades.volume, dtype=np.float64), starts)
    price_volume = np.add.reduceat(np.asarray(trades.price) * np.asarray(trades.volume), starts)
    side_sign = np.where(np.asarray(trades.side) == "b", 1.0, -1.0)
    signed_volume = np.add.reduceat(np.asarray(trades.volume) * side_sign, starts)
    return timestamps, price_volume / volume, volume, signed_volume


def load_data():
    raw = []
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        raw.append((five_minute_bars(trades), build_tick_bars(trades, TICK_BAR_TRADES)))
    timestamps = raw[0][0][0]
    for bars, _ in raw[1:]:
        timestamps = np.intersect1d(timestamps, bars[0])
    prices, volumes, signed_volumes = [], [], []
    for bars, _ in raw:
        indices = np.searchsorted(bars[0], timestamps)
        prices.append(bars[1][indices])
        volumes.append(bars[2][indices])
        signed_volumes.append(bars[3][indices])
    return (
        timestamps,
        np.column_stack(prices),
        np.column_stack(volumes),
        np.column_stack(signed_volumes),
        [item[1] for item in raw],
    )


def weighted_moving_average(values, window):
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    result = np.full_like(values, np.nan, dtype=float)
    for column in range(values.shape[1]):
        result[window - 1 :, column] = np.convolve(values[:, column], weights[::-1], mode="valid")
    return result


def hull_moving_average(log_price, window):
    half = weighted_moving_average(log_price, window // 2)
    full = weighted_moving_average(log_price, window)
    return weighted_moving_average(2.0 * half - full, int(np.sqrt(window)))


def ewma(log_price, span):
    alpha = 2.0 / (span + 1.0)
    result = np.empty_like(log_price)
    result[0] = log_price[0]
    for row in range(1, len(log_price)):
        result[row] = alpha * log_price[row] + (1.0 - alpha) * result[row - 1]
    return result


def lagged_slope(values):
    result = np.full_like(values, np.nan)
    result[SLOPE_LAG:] = values[SLOPE_LAG:] - values[:-SLOPE_LAG]
    return result


def trailing_sum(values, window):
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window - 1 :] = cumulative[window:] - cumulative[:-window]
    return result


def rolling_volatility(log_price):
    returns = np.diff(log_price, axis=0)
    sums = trailing_sum(returns, VOLATILITY_WINDOW)
    squares = trailing_sum(returns * returns, VOLATILITY_WINDOW)
    variance = squares / VOLATILITY_WINDOW - (sums / VOLATILITY_WINDOW) ** 2
    result = np.full_like(log_price, np.nan)
    result[1:] = np.sqrt(np.maximum(variance, 1e-12))
    return result


def build_profile_features(timestamps, price, tick_bars):
    shape = price.shape
    output = {
        "hvn_distance_bins": np.full(shape, np.nan),
        "lvn_distance_bins": np.full(shape, np.nan),
        "hvn_prominence": np.full(shape, np.nan),
        "hvn_acceptance": np.full(shape, np.nan),
        "profile_location": np.full(shape, np.nan),
        "profile_bin_width": np.full(shape, np.nan),
        "profile_atr": np.full(shape, np.nan),
        "completed_tick_bars": np.full(shape, np.nan),
    }
    for column, info in enumerate(tick_bars):
        for row, timestamp in enumerate(timestamps):
            # The five-minute row timestamp is its open. Only tick bars ending before
            # that row's close are visible; partial 300-trade bars are absent by construction.
            decision_close = float(timestamp + FIVE_MINUTES)
            end = int(np.searchsorted(info.end_ts, decision_close, side="left"))
            output["completed_tick_bars"][row, column] = end
            if end < PROFILE_LOOKBACK:
                continue
            atr_start = max(0, end - PROFILE_ATR_LOOKBACK)
            profile_atr = float(np.mean(info.high[atr_start:end] - info.low[atr_start:end]))
            if not np.isfinite(profile_atr) or profile_atr <= 0.0:
                continue
            decision_price = float(price[row, column])
            bin_width = max(profile_atr * PROFILE_BIN_ATR_MULTIPLE, decision_price * PROFILE_BIN_PRICE_FLOOR)
            profile = profile_from_info_bars(
                info,
                end,
                lookback_bars=PROFILE_LOOKBACK,
                bin_size=bin_width,
                top_hvn=PROFILE_TOP_HVN,
            )
            if not profile.hvn_idx.size or not profile.lvn_idx.size:
                continue
            hvn_prices = profile.bin_centers[profile.hvn_idx]
            lvn_prices = profile.bin_centers[profile.lvn_idx]
            nearest_hvn_position = int(np.argmin(np.abs(hvn_prices - decision_price)))
            nearest_lvn_position = int(np.argmin(np.abs(lvn_prices - decision_price)))
            nearest_hvn_index = int(profile.hvn_idx[nearest_hvn_position])
            hvn_distance = (decision_price - hvn_prices[nearest_hvn_position]) / bin_width
            lvn_distance = (decision_price - lvn_prices[nearest_lvn_position]) / bin_width
            occupied_volume = profile.volume[profile.volume > 0.0]
            prominence = float(profile.volume[nearest_hvn_index] / np.mean(occupied_volume))
            profile_start = end - PROFILE_LOOKBACK
            low = float(np.min(info.low[profile_start:end]))
            high = float(np.max(info.high[profile_start:end]))
            location = 2.0 * (decision_price - low) / max(high - low, bin_width) - 1.0
            acceptance = float(np.exp(-abs(hvn_distance)) * np.tanh(max(np.log(prominence), 0.0)))
            output["hvn_distance_bins"][row, column] = hvn_distance
            output["lvn_distance_bins"][row, column] = lvn_distance
            output["hvn_prominence"][row, column] = prominence
            output["hvn_acceptance"][row, column] = acceptance
            output["profile_location"][row, column] = np.clip(location, -1.0, 1.0)
            output["profile_bin_width"][row, column] = bin_width
            output["profile_atr"][row, column] = profile_atr
    return output


def causal_features(timestamps, price, volume, signed_volume, tick_bars):
    log_price = np.log(price)
    features = {"volatility": rolling_volatility(log_price)}
    for window in sorted({value for config in CONFIGURATIONS for value in config["hma_windows"]}):
        features[f"hma_{window}"] = lagged_slope(hull_moving_average(log_price, window))
    for span in sorted({value for config in CONFIGURATIONS for value in config["ewma_spans"]}):
        features[f"ewma_{span}"] = lagged_slope(ewma(log_price, span))
    total_volume = trailing_sum(volume, VWAP_WINDOW)
    features["vwap_displacement"] = log_price - np.log(trailing_sum(price * volume, VWAP_WINDOW) / total_volume)
    features["flow"] = trailing_sum(signed_volume, FLOW_WINDOW) / trailing_sum(volume, FLOW_WINDOW)
    features.update(build_profile_features(timestamps, price, tick_bars))
    return features


def bounded(value, scale):
    return np.tanh(value / np.maximum(scale, 1e-12))


def score_state(features, row, config):
    volatility = features["volatility"][row]
    slope_scale = volatility * np.sqrt(SLOPE_LAG)
    slopes = np.stack(
        [
            features[f"hma_{config['hma_windows'][0]}"][row],
            features[f"hma_{config['hma_windows'][1]}"][row],
            features[f"ewma_{config['ewma_spans'][0]}"][row],
            features[f"ewma_{config['ewma_spans'][1]}"][row],
        ]
    )
    trend_components = bounded(slopes, slope_scale)
    trend_votes = np.sum(trend_components > 0.0, axis=0)
    displacement = features["vwap_displacement"][row]
    flow = features["flow"][row]
    hvn_distance = features["hvn_distance_bins"][row]
    lvn_distance = features["lvn_distance_bins"][row]
    acceptance = features["hvn_acceptance"][row]
    location = features["profile_location"][row]
    weights = config["profile_weights"]
    profile_weight = sum(weights.values())
    if profile_weight > 0.0:
        hvn_state = 0.5 * np.tanh(hvn_distance / 2.0) + 0.5 * acceptance
        lvn_state = np.tanh(lvn_distance / 2.0)
        profile_score = weights["hvn_state"] * hvn_state + weights["lvn_state"] * lvn_state + weights["location"] * location
        profile_composite = profile_score / profile_weight
        profile_eligible = (
            np.isfinite(profile_composite)
            & (profile_composite >= config["minimum_profile_composite"])
            & (acceptance >= config["minimum_hvn_acceptance"])
            & (lvn_distance >= config["minimum_lvn_distance_bins"])
        )
    else:
        profile_score = np.zeros_like(displacement)
        profile_eligible = np.ones_like(displacement, dtype=bool)
    score = (
        0.15 * np.sum(trend_components, axis=0)
        + 0.12 * bounded(displacement, volatility * np.sqrt(VWAP_WINDOW))
        + 0.08 * bounded(flow, 0.05)
        + profile_score
    )
    finite = np.isfinite(score)
    eligible = (
        finite
        & (trend_votes >= config["minimum_trend_votes"])
        & (displacement >= config["minimum_displacement"])
        & (flow >= config["minimum_flow"])
        & (score >= config["minimum_score"])
        & profile_eligible
    )
    return score, eligible


def target_weights(features, row, config, current_asset):
    score, eligible = score_state(features, row, config)
    if not np.any(eligible):
        return np.zeros(len(ASSETS)), -1
    challenger = int(np.argmax(np.where(eligible, score, -np.inf)))
    if current_asset >= 0 and eligible[current_asset] and score[challenger] <= score[current_asset] + config["switch_buffer"]:
        challenger = current_asset
    weights = np.zeros(len(ASSETS))
    weights[challenger] = 1.0
    return weights, challenger


def simulate(price, features, start, end, config):
    weights = np.zeros(price.shape[1])
    current_asset = -1
    equity = 1.0
    curve = [equity]
    turnover_total = 0.0
    cost_paid = 0.0
    trades = 0
    switches = 0
    rebalances = 0
    invested_bars = 0
    for row in range(start, end):
        if (row - start) % REBALANCE_BARS == 0:
            target, target_asset = target_weights(features, row, config, current_asset)
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * COST_BPS_PER_UNIT_TURNOVER / 10_000.0
            equity *= 1.0 - cost
            turnover_total += turnover
            cost_paid += cost
            if turnover > 0.0:
                trades += 1
            if current_asset >= 0 and target_asset >= 0 and target_asset != current_asset:
                switches += 1
            weights, current_asset = target, target_asset
            rebalances += 1
        # State through row t executes at raw VWAP t+1, then earns t+1 to t+2.
        equity *= 1.0 + float((price[row + 2] / price[row + 1] - 1.0) @ weights)
        invested_bars += int(current_asset >= 0)
        curve.append(equity)
    if current_asset >= 0:
        liquidation = float(np.abs(weights).sum())
        cost = liquidation * COST_BPS_PER_UNIT_TURNOVER / 10_000.0
        equity *= 1.0 - cost
        turnover_total += liquidation
        cost_paid += cost
        trades += 1
        curve[-1] = equity
    curve = np.asarray(curve)
    drawdown = curve / np.maximum.accumulate(curve) - 1.0
    return {
        "return": float(equity - 1.0),
        "max_drawdown": float(np.min(drawdown)),
        "trade_count": int(trades),
        "asset_switches": int(switches),
        "rebalance_count": int(rebalances),
        "invested_fraction": float(invested_bars / max(end - start, 1)),
        "total_one_way_turnover": float(turnover_total),
        "estimated_cost_paid": float(cost_paid),
    }


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def feature_coverage(features, warmup, total_rows):
    start = warmup
    end = total_rows - 2
    rows = max(end - start, 0)
    result = {"eligible_five_minute_rows": rows, "assets": {}}
    for column, asset in enumerate(ASSETS):
        finite = np.isfinite(features["hvn_distance_bins"][start:end, column])
        result["assets"][asset] = {
            "finite_rows": int(np.sum(finite)),
            "coverage_fraction": float(np.mean(finite)) if finite.size else 0.0,
            "median_bin_width": float(np.nanmedian(features["profile_bin_width"][start:end, column])),
            "median_profile_atr": float(np.nanmedian(features["profile_atr"][start:end, column])),
            "median_hvn_distance_bins": float(np.nanmedian(features["hvn_distance_bins"][start:end, column])),
            "median_lvn_distance_bins": float(np.nanmedian(features["lvn_distance_bins"][start:end, column])),
            "median_hvn_prominence": float(np.nanmedian(features["hvn_prominence"][start:end, column])),
        }
    return result


def build_report(timestamps, price, features):
    max_hma = max(max(config["hma_windows"]) for config in CONFIGURATIONS)
    max_ewma = max(max(config["ewma_spans"]) for config in CONFIGURATIONS)
    warmup = max(max_hma + int(np.sqrt(max_hma)) + SLOPE_LAG, max_ewma, PROFILE_LOOKBACK, VWAP_WINDOW, FLOW_WINDOW, VOLATILITY_WINDOW)
    boundaries = np.linspace(warmup, len(timestamps) - 2, 4, dtype=int)
    folds = []
    for index in range(3):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        folds.append(
            {
                "fold": index + 1,
                "start_index": start,
                "end_index_exclusive": end,
                "signal_start": iso_timestamp(timestamps[start]),
                "signal_end": iso_timestamp(timestamps[end - 1]),
                "last_return_end": iso_timestamp(timestamps[end + 1]),
            }
        )
    results = []
    for config in CONFIGURATIONS:
        fold_results = [simulate(price, features, fold["start_index"], fold["end_index_exclusive"], config) for fold in folds]
        returns = [item["return"] for item in fold_results]
        drawdowns = [item["max_drawdown"] for item in fold_results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        results.append(
            {
                "configuration": config,
                "folds": fold_results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "accept": bool(accepted),
            }
        )
    controls = []
    for config in CONTROL_CONFIGURATIONS:
        fold_results = [
            simulate(price, features, fold["start_index"], fold["end_index_exclusive"], config)
            for fold in folds
        ]
        returns = [item["return"] for item in fold_results]
        drawdowns = [item["max_drawdown"] for item in fold_results]
        controls.append(
            {
                "configuration": config,
                "role": "fixed matched momentum/VWAP/flow benchmark without profile features",
                "folds": fold_results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
            }
        )
    for result, control in zip(results, controls):
        deltas = [
            float(candidate["return"] - baseline["return"])
            for candidate, baseline in zip(result["folds"], control["folds"])
        ]
        result["comparison_to_matched_control"] = {
            "control_name": control["configuration"]["name"],
            "fold_return_deltas": deltas,
            "mean_return_delta": float(result["mean_return"] - control["mean_return"]),
            "improved_folds": int(sum(delta > 0.0 for delta in deltas)),
            "improved_all_folds": bool(all(delta > 0.0 for delta in deltas)),
        }
    improving_names = [
        item["configuration"]["name"]
        for item in results
        if item["comparison_to_matched_control"]["improved_all_folds"]
    ]
    improvement_conclusion = (
        "PROFILE IMPROVEMENT: the following variants beat their individually matched no-profile controls in every fold: " + ", ".join(improving_names) + "."
        if improving_names
        else "NO ROBUST PROFILE IMPROVEMENT: no profile ensemble beat its individually matched no-profile control in every fold."
    )
    accepted_names = [item["configuration"]["name"] for item in results if item["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed all fixed net-of-cost folds."
        if accepted_names
        else "REJECT: no fixed profile-trend ensemble was positive in all three net-of-cost folds with worst-fold drawdown no deeper than -20%."
    )
    return {
        "study": "causal_300_tick_profile_trend_ensemble",
        "data": {
            "assets": list(ASSETS),
            "common_five_minute_bars": int(len(timestamps)),
            "start": iso_timestamp(timestamps[0]),
            "end": iso_timestamp(timestamps[-1]),
        },
        "protocol": {
            "source": "Local Kraken raw trades; five-minute raw VWAP, volume, and signed aggressor volume are aggregated directly from prints.",
            "profile_construction": {
                "information_bar_builder": "stink_quoter.strategy.bars.build_tick_bars",
                "profile_builder": "stink_quoter.strategy.profile.profile_from_info_bars",
                "trades_per_tick_bar": TICK_BAR_TRADES,
                "profile_lookback_completed_tick_bars": PROFILE_LOOKBACK,
                "profile_atr_lookback_completed_tick_bars": PROFILE_ATR_LOOKBACK,
                "bin_width": "max(0.35 * mean high-low of the latest 48 completed 300-tick bars, decision raw-VWAP * 0.0005)",
                "top_hvn": PROFILE_TOP_HVN,
                "mapping": "For five-minute bar t, include only 300-tick bars with end_ts strictly before t+300 seconds. The incomplete trailing tick bar is dropped. The resulting profile maps only to that later completed five-minute decision bar.",
            },
            "profile_features": {
                "hvn_distance_bins": "signed (decision raw-VWAP - nearest HVN) / causal bin width",
                "lvn_distance_bins": "signed (decision raw-VWAP - nearest LVN) / causal bin width",
                "hvn_prominence": "nearest-HVN bin volume divided by mean nonempty-bin volume",
                "hvn_acceptance": "exp(-abs(HVN distance)) times positive bounded log prominence",
                "profile_location": "decision raw-VWAP mapped to [-1, 1] between the causal profile low and high",
            },
            "ensemble": "Four HMA/EWMA slope signals contribute 60%, VWAP displacement 12%, signed trade flow 8%, and profile state 20%. Every entry needs 3/4 or 4/4 positive slope votes; no moving-average crossover is used and profile state never replaces momentum permission.",
            "execution": "A signal using completed five-minute bar t executes no earlier than raw VWAP t+1 and earns only the t+1 to t+2 return. One asset or cash; decisions every 24 bars, with fixed switching buffers.",
            "costs": "10 bps per unit of one-way turnover, including fold-opening changes, switches/cash changes, and final liquidation.",
            "folds": "Three chronological contiguous signal intervals after common warmup; every fold starts from cash and ends liquidated.",
            "fixed_configurations": "All configurations were defined before fold evaluation; folds are evaluation only, not tuning or selection.",
            "acceptance_rule": "A configuration passes only if all three folds have positive net return and worst-fold maximum drawdown is at least -20%.",
        },
        "profile_feature_coverage": feature_coverage(features, warmup, len(timestamps)),
        "matched_controls": controls,
        "improvement_conclusion": improvement_conclusion,
        "folds": folds,
        "results": results,
        "conclusion": conclusion,
    }


def markdown(report):
    lines = [
        "# Causal 300-Tick Profile + Trend Ensemble",
        "",
        "## Decision",
        "",
        report["conclusion"],
        "",
        "Acceptance requires one fixed configuration to have positive net return in all three chronological folds and worst-fold maximum drawdown no deeper than -20%.",
        "",
        "## Data, Causality, and Execution",
        "",
        f"- Local Kraken raw trades for {', '.join(report['data']['assets'])}: {report['data']['common_five_minute_bars']:,} common five-minute bars from {report['data']['start']} through {report['data']['end']}.",
        "- Five-minute price is raw-trade VWAP; volume and signed aggressor volume are aggregated from those same prints.",
        "- A decision using completed bar $t$ executes at raw VWAP $t+1$ and earns only $t+1$ to $t+2$. There is no same-bar execution.",
        "- The portfolio holds at most one asset or cash, decides every 24 five-minute bars, and retains an eligible incumbent unless a challenger clears the fixed switching buffer.",
        "- Each chronological fold starts from cash and ends liquidated. Costs are 10 bps per unit of one-way turnover, including entries, exits, two-unit asset switches, and terminal liquidation.",
        "",
        "## Causal Profile Construction",
        "",
        "- `build_tick_bars(trades, 300)` creates information bars and drops the incomplete trailing group. Each profile uses the latest 96 completed 300-tick bars.",
        "- For a five-minute decision bar timestamped $t$, only tick bars with `end_ts < t + 300 seconds` enter the profile. Thus no tick bar finishing in a later decision interval can map backward.",
        "- `profile_from_info_bars` constructs volume by typical-price bin and identifies the five strongest local HVNs plus causal LVNs.",
        "- Profile ATR is the mean high-low range of the latest 48 completed tick bars. Bin width is `max(0.35 × profile ATR, decision VWAP × 0.0005)`.",
        "- Features are signed distance to nearest HVN and LVN in bin-width units, nearest-HVN volume prominence, HVN acceptance (near-node distance weighted by prominence), and price location from -1 at profile low to +1 at profile high.",
        "",
        "## Ensemble Design",
        "",
        "Four multi-horizon votes are lagged slopes of fast/slow HMA and fast/slow recursive EWMA on log raw-VWAP. This is explicitly not a moving-average crossover. HMA/EWMA slopes supply 60% of continuous score, VWAP displacement 12%, signed flow 8%, and profile location/acceptance/fill-area state 20%. Every entry still requires at least three positive momentum votes, positive VWAP displacement, and positive signed flow; profile structure acts alongside momentum rather than replacing it. Every profile variant has an individually matched fixed control with identical horizons, momentum/VWAP/flow gates, score floor, and switching buffer but no profile contribution or profile gate.",
        "",
        "## Profile Feature Coverage",
        "",
        "Coverage is measured on common five-minute feature rows after the ensemble warmup and before the two terminal rows reserved for next-bar execution.",
        "",
        "| Asset | Finite rows | Coverage | Median bin width | Median profile ATR | Median HVN distance (bins) | Median LVN distance (bins) | Median HVN prominence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for asset, stats in report["profile_feature_coverage"]["assets"].items():
        lines.append(
            f"| {asset} | {stats['finite_rows']:,} | {stats['coverage_fraction']:.2%} | {stats['median_bin_width']:.6g} | "
            f"{stats['median_profile_atr']:.6g} | {stats['median_hvn_distance_bins']:.2f} | "
            f"{stats['median_lvn_distance_bins']:.2f} | {stats['median_hvn_prominence']:.2f} |"
        )
    lines += [
        "",
        "## Fixed Configurations",
        "",
        "| Configuration | HMA | EWMA | Votes | Min VWAP disp. | Min flow | Min score | Min profile | Min HVN acceptance | Min LVN dist. | Profile weights H/L/P | Switch buffer |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for control in report["matched_controls"]:
        control_config = control["configuration"]
        lines.append(
            f"| {control_config['name']} | {'/'.join(map(str, control_config['hma_windows']))} | "
            f"{'/'.join(map(str, control_config['ewma_spans']))} | {control_config['minimum_trend_votes']}/4 | "
            f"{control_config['minimum_displacement']:.3%} | {control_config['minimum_flow']:.2%} | "
            f"{control_config['minimum_score']:.2f} | n/a | n/a | n/a | 0/0/0 | {control_config['switch_buffer']:.2f} |"
        )
    for item in report["results"]:
        config = item["configuration"]
        weights = config["profile_weights"]
        lines.append(
            f"| {config['name']} | {'/'.join(map(str, config['hma_windows']))} | {'/'.join(map(str, config['ewma_spans']))} | "
            f"{config['minimum_trend_votes']}/4 | {config['minimum_displacement']:.3%} | {config['minimum_flow']:.2%} | "
            f"{config['minimum_score']:.2f} | {config['minimum_profile_composite']:.2f} | {config['minimum_hvn_acceptance']:.2f} | "
            f"{config['minimum_lvn_distance_bins']:.2f} | {weights['hvn_state']:.2f}/{weights['lvn_state']:.2f}/{weights['location']:.2f} | {config['switch_buffer']:.2f} |"
        )
    lines += [
        "",
        "H/L/P denotes HVN state, LVN fill-area state, and profile location. Profile variants assign them 20% in total; the remaining 80% is momentum/VWAP/flow state. Each no-profile control keeps every non-profile setting of its named profile variant.",
        "",
        "## Net-of-Cost Fold Results",
        "",
        "| Configuration | Fold | Signal period (UTC) | Return | MDD | Trades | Switches | Turnover | Invested | Pass |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for control in report["matched_controls"]:
        for fold, metrics in zip(report["folds"], control["folds"]):
            fold_pass = metrics["return"] > 0.0 and metrics["max_drawdown"] >= -0.20
            lines.append(
                f"| {control['configuration']['name']} | {fold['fold']} | {fold['signal_start'][:10]} to {fold['signal_end'][:10]} | "
                f"{metrics['return']:.2%} | {metrics['max_drawdown']:.2%} | {metrics['trade_count']} | {metrics['asset_switches']} | "
                f"{metrics['total_one_way_turnover']:.1f} | {metrics['invested_fraction']:.1%} | {'yes' if fold_pass else 'no'} |"
            )
    for item in report["results"]:
        for fold, metrics in zip(report["folds"], item["folds"]):
            fold_pass = metrics["return"] > 0.0 and metrics["max_drawdown"] >= -0.20
            lines.append(
                f"| {item['configuration']['name']} | {fold['fold']} | {fold['signal_start'][:10]} to {fold['signal_end'][:10]} | "
                f"{metrics['return']:.2%} | {metrics['max_drawdown']:.2%} | {metrics['trade_count']} | {metrics['asset_switches']} | "
                f"{metrics['total_one_way_turnover']:.1f} | {metrics['invested_fraction']:.1%} | {'yes' if fold_pass else 'no'} |"
            )
    lines += [
        "",
        "## Incremental Profile Result Versus Matched Control",
        "",
        "| Profile configuration | Fold 1 return delta | Fold 2 return delta | Fold 3 return delta | Mean return delta | Improved folds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        comparison = item["comparison_to_matched_control"]
        deltas = comparison["fold_return_deltas"]
        lines.append(
            f"| {item['configuration']['name']} | {deltas[0]:+.2%} | {deltas[1]:+.2%} | {deltas[2]:+.2%} | "
            f"{comparison['mean_return_delta']:+.2%} | {comparison['improved_folds']}/3 |"
        )
    lines += [
        "",
        report["improvement_conclusion"],
        "",
        "## Configuration Summary",
        "",
        "| Configuration | Mean return | Positive folds | Worst fold MDD | Accepted |",
        "|---|---:|---:|---:|---|",
    ]
    for item in report["results"]:
        lines.append(
            f"| {item['configuration']['name']} | {item['mean_return']:.2%} | {item['positive_folds']}/3 | "
            f"{item['worst_fold_drawdown']:.2%} | {'ACCEPT' if item['accept'] else 'REJECT'} |"
        )
    lines += [
        "",
        "## Conclusion",
        "",
        report["conclusion"],
        "",
        report["improvement_conclusion"],
        "",
    ]
    return "\n".join(lines)


def main():
    timestamps, price, volume, signed_volume, tick_bars = load_data()
    features = causal_features(timestamps, price, volume, signed_volume, tick_bars)
    report = build_report(timestamps, price, features)
    (HERE / "profile_trend_ensemble.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "PROFILE_TREND_ENSEMBLE.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "configurations": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
