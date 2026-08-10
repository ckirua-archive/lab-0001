#!/usr/bin/env python3
"""Causal portfolio-risk overlays for 300-tick-profile momentum positions."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STINK_QUOTER = ROOT / "stink-quoter"
if str(STINK_QUOTER) not in sys.path:
    sys.path.insert(0, str(STINK_QUOTER))

from stink_quoter.data.kraken import load_trades  # noqa: E402
from stink_quoter.strategy.bars import build_tick_bars  # noqa: E402

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
BAR_SECONDS = 300
TICK_BAR_TRADES = 300
PROFILE_BARS = 48
REBALANCE_BARS = 576  # Two-day signal/risk rebalance; hard-loss liquidation remains immediate.
VOL_WINDOW = 288
CORRELATION_WINDOW = 576
EDGE_WINDOW = 288
FAST_MOMENTUM = 48
SLOW_MOMENTUM = 288
COST_BPS_PER_UNIT_TURNOVER = 10.0
STARTING_EQUITY_USD = 100.0
ANNUAL_BARS = 365.0 * 24.0 * 12.0

# Fixed before fold evaluation. The baseline has explicit limits but no risk scaling.
CONFIGURATIONS = (
    {
        "name": "unscaled_baseline",
        "overlay": False,
        "annual_volatility_target": None,
        "per_asset_cap": 0.60,
        "gross_cap": 1.00,
        "net_cap": 0.60,
        "drawdown_soft": None,
        "drawdown_hard": None,
        "drawdown_floor": 1.00,
        "correlation_strength": 0.00,
        "edge_tilt": 0.00,
        "edge_gate": None,
        "inventory_step": 1.00,
    },
    {
        "name": "overlay_defensive",
        "overlay": True,
        "annual_volatility_target": 0.24,
        "per_asset_cap": 0.30,
        "gross_cap": 0.70,
        "net_cap": 0.30,
        "drawdown_soft": -0.06,
        "drawdown_hard": -0.12,
        "drawdown_floor": 0.25,
        "correlation_strength": 1.00,
        "edge_tilt": 0.35,
        "edge_gate": -0.25,
        "inventory_step": 0.12,
    },
    {
        "name": "overlay_balanced",
        "overlay": True,
        "annual_volatility_target": 0.32,
        "per_asset_cap": 0.38,
        "gross_cap": 0.90,
        "net_cap": 0.38,
        "drawdown_soft": -0.08,
        "drawdown_hard": -0.15,
        "drawdown_floor": 0.30,
        "correlation_strength": 0.75,
        "edge_tilt": 0.45,
        "edge_gate": 0.00,
        "inventory_step": 0.16,
    },
    {
        "name": "overlay_tight_concentration",
        "overlay": True,
        "annual_volatility_target": 0.28,
        "per_asset_cap": 0.25,
        "gross_cap": 0.75,
        "net_cap": 0.25,
        "drawdown_soft": -0.07,
        "drawdown_hard": -0.13,
        "drawdown_floor": 0.25,
        "correlation_strength": 1.35,
        "edge_tilt": 0.30,
        "edge_gate": 0.50,
        "inventory_step": 0.10,
    },
)


def rolling_profile_state(info):
    """Volume-weighted center/dispersion from prior completed 300-trade bars."""
    typical = info.typical.astype(float)
    weight = info.volume.astype(float)
    weighted = typical * weight
    weighted2 = typical * typical * weight
    pw = np.concatenate(([0.0], np.cumsum(weight)))
    px = np.concatenate(([0.0], np.cumsum(weighted)))
    px2 = np.concatenate(([0.0], np.cumsum(weighted2)))
    center = np.full(len(info), np.nan)
    dispersion = np.full(len(info), np.nan)
    for end in range(PROFILE_BARS, len(info) + 1):
        start = end - PROFILE_BARS
        total = pw[end] - pw[start]
        mean = (px[end] - px[start]) / total
        variance = (px2[end] - px2[start]) / total - mean * mean
        center[end - 1] = mean
        dispersion[end - 1] = np.sqrt(max(variance, 1e-12)) / mean
    return center, dispersion


def load_market_data():
    """Load each raw-trade set once and retain only five-minute and profile arrays."""
    five_minute = []
    profiles = []
    trade_counts = {}
    tick_bar_counts = {}
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        trade_counts[asset] = int(len(trades))
        bucket = (trades.ts // BAR_SECONDS).astype(np.int64) * BAR_SECONDS
        timestamps, starts = np.unique(bucket, return_index=True)
        bar_volume = np.add.reduceat(trades.volume, starts)
        bar_vwap = np.add.reduceat(trades.price * trades.volume, starts) / bar_volume
        five_minute.append((timestamps, bar_vwap))
        info = build_tick_bars(trades, TICK_BAR_TRADES)
        center, dispersion = rolling_profile_state(info)
        profiles.append((info.end_ts.copy(), center, dispersion))
        tick_bar_counts[asset] = int(len(info))
        del trades, info

    timestamps = five_minute[0][0]
    for asset_timestamps, _ in five_minute[1:]:
        timestamps = np.intersect1d(timestamps, asset_timestamps)
    price = np.column_stack([
        values[np.searchsorted(asset_timestamps, timestamps)]
        for asset_timestamps, values in five_minute
    ])
    profile_center = np.full_like(price, np.nan)
    profile_dispersion = np.full_like(price, np.nan)
    decision_times = timestamps + BAR_SECONDS
    for column, (end_ts, center, dispersion) in enumerate(profiles):
        # side=right admits only a 300-trade bar whose final print is at/before decision time.
        indices = np.searchsorted(end_ts, decision_times, side="right") - 1
        valid = indices >= 0
        profile_center[valid, column] = center[indices[valid]]
        profile_dispersion[valid, column] = dispersion[indices[valid]]
    return timestamps, price, profile_center, profile_dispersion, trade_counts, tick_bar_counts


def trailing_covariance(returns, row, window):
    sample = returns[row - window + 1 : row + 1]
    return np.cov(sample, rowvar=False, ddof=1)


def causal_signal(price, profile_center, profile_dispersion):
    """Cross-sectional direction/strength fixed upstream, never by an overlay."""
    log_price = np.log(price)
    returns = np.zeros_like(log_price)
    returns[1:] = np.diff(log_price, axis=0)
    direction = np.zeros_like(price)
    strength = np.zeros_like(price)
    edge_z = np.zeros_like(price)
    start = max(SLOW_MOMENTUM, VOL_WINDOW, CORRELATION_WINDOW, EDGE_WINDOW) + 1
    strategy_payoff = np.zeros_like(price)
    for row in range(start, len(price)):
        history = returns[row - VOL_WINDOW + 1 : row + 1]
        volatility = np.std(history, axis=0, ddof=1)
        fast_z = (log_price[row] - log_price[row - FAST_MOMENTUM]) / np.maximum(
            volatility * np.sqrt(FAST_MOMENTUM), 1e-12
        )
        slow_z = (log_price[row] - log_price[row - SLOW_MOMENTUM]) / np.maximum(
            volatility * np.sqrt(SLOW_MOMENTUM), 1e-12
        )
        profile_z = (log_price[row] - np.log(profile_center[row])) / np.maximum(
            profile_dispersion[row], volatility * np.sqrt(PROFILE_BARS)
        )
        score = 0.30 * np.tanh(fast_z) + 0.50 * np.tanh(slow_z) + 0.20 * np.tanh(profile_z)
        if np.all(np.isfinite(score)):
            long_asset = int(np.argmax(score))
            short_asset = int(np.argmin(score))
            spread = float(score[long_asset] - score[short_asset])
            if spread >= 0.25:
                pair_strength = float(np.clip((spread - 0.25) / 1.25, 0.10, 1.0))
                direction[row, long_asset] = 1.0
                direction[row, short_asset] = -1.0
                strength[row, long_asset] = pair_strength
                strength[row, short_asset] = pair_strength
        # This outcome is known at row: the preceding signal direction times the just-finished return.
        strategy_payoff[row] = direction[row - 1] * returns[row]
        edge_sample = strategy_payoff[row - EDGE_WINDOW + 1 : row + 1]
        edge_mean = np.mean(edge_sample, axis=0)
        edge_stderr = np.std(edge_sample, axis=0, ddof=1) / np.sqrt(EDGE_WINDOW)
        edge_z[row] = np.clip(edge_mean / np.maximum(edge_stderr, 1e-12), -2.0, 2.0)
    return returns, direction, strength, edge_z, start


def raw_weights(direction, strength, covariance):
    volatility = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    score = direction * strength / volatility
    gross = np.abs(score).sum()
    return score / gross if gross > 0.0 else np.zeros_like(score)


def enforce_net_cap(weights, net_cap):
    net = float(weights.sum())
    if abs(net) <= net_cap + 1e-12:
        return weights, False
    adjusted = weights.copy()
    if net > 0.0:
        positive = adjusted > 0.0
        positive_total = adjusted[positive].sum()
        negative_total = -adjusted[adjusted < 0.0].sum()
        allowed_positive = negative_total + net_cap
        adjusted[positive] *= allowed_positive / positive_total
    else:
        negative = adjusted < 0.0
        negative_total = -adjusted[negative].sum()
        positive_total = adjusted[adjusted > 0.0].sum()
        allowed_negative = positive_total + net_cap
        adjusted[negative] *= allowed_negative / negative_total
    return adjusted, True


def constrained_target(raw, current, covariance, edge, drawdown, config, events):
    """Magnitude-only overlay; output is zero or has each raw signal's sign."""
    desired = raw.copy()
    if config["overlay"]:
        volatility = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
        corr = covariance / np.maximum(np.outer(volatility, volatility), 1e-12)
        magnitude = np.abs(desired)
        total = magnitude.sum()
        penalty = np.ones(len(desired))
        if total > 0.0:
            for i in range(len(desired)):
                other = np.ones(len(desired), dtype=bool)
                other[i] = False
                correlated_weight = np.sum(np.abs(corr[i]) * magnitude * other) / total
                penalty[i] += config["correlation_strength"] * correlated_weight
            if np.any(penalty > 1.0 + 1e-12):
                events["correlation_control"] += 1
        desired /= penalty

        # Causal signal-conditioned EV only changes magnitude: an unfavorable estimate
        # may zero a position, while the nonnegative multiplier can never reverse it.
        edge_multiplier = np.where(
            edge >= config["edge_gate"],
            np.clip(1.0 + config["edge_tilt"] * edge, 0.35, 1.35),
            0.0,
        )
        desired *= edge_multiplier

        portfolio_sigma = float(np.sqrt(max(desired @ covariance @ desired, 0.0)))
        target_bar_sigma = config["annual_volatility_target"] / np.sqrt(ANNUAL_BARS)
        if portfolio_sigma > 0.0:
            scale = min(1.0, target_bar_sigma / portfolio_sigma)
            if scale < 1.0 - 1e-12:
                events["volatility_target"] += 1
            desired *= scale

        if drawdown <= config["drawdown_soft"]:
            span = config["drawdown_soft"] - config["drawdown_hard"]
            dd_scale = np.clip((drawdown - config["drawdown_hard"]) / span, 0.0, 1.0)
            dd_scale = config["drawdown_floor"] + (1.0 - config["drawdown_floor"]) * dd_scale
            desired *= dd_scale
            events["drawdown_derisk"] += 1

    before_asset_cap = desired.copy()
    desired = np.sign(desired) * np.minimum(np.abs(desired), config["per_asset_cap"])
    if np.any(np.abs(before_asset_cap) > config["per_asset_cap"] + 1e-12):
        events["per_asset_cap"] += 1
    gross = float(np.abs(desired).sum())
    if gross > config["gross_cap"]:
        desired *= config["gross_cap"] / gross
        events["gross_cap"] += 1
    desired, net_hit = enforce_net_cap(desired, config["net_cap"])
    if net_hit:
        events["net_cap"] += 1

    # Existing inventory cannot accelerate by more than the fixed step. Reductions are immediate;
    # a sign change liquidates now and may establish the opposite sign at the next rebalance.
    target = desired.copy()
    for i in range(len(target)):
        if target[i] == 0.0 or np.sign(target[i]) != np.sign(current[i]):
            if current[i] != 0.0 and target[i] != 0.0:
                target[i] = 0.0
                events["inventory_sign_liquidation"] += 1
            continue
        increase = abs(target[i]) - abs(current[i])
        if increase > config["inventory_step"]:
            target[i] = np.sign(target[i]) * (abs(current[i]) + config["inventory_step"])
            events["inventory_step_cap"] += 1
    # Inventory pacing can alter the mix, so re-assert portfolio caps on the final target.
    target = np.sign(target) * np.minimum(np.abs(target), config["per_asset_cap"])
    gross = float(np.abs(target).sum())
    if gross > config["gross_cap"]:
        target *= config["gross_cap"] / gross
        events["gross_cap"] += 1
    target, net_hit = enforce_net_cap(target, config["net_cap"])
    if net_hit:
        events["net_cap"] += 1
    return target


def simulate(price, returns, direction, strength, edge_z, start, end, config):
    weights = np.zeros(len(ASSETS))
    equity = STARTING_EQUITY_USD
    peak = equity
    curve = [equity]
    turnover_total = 0.0
    terminal_turnover = 0.0
    cost_usd = 0.0
    peak_gross = peak_net = peak_single = 0.0
    exposure_violations = 0
    hard_risk_off = False
    events = {
        "volatility_target": 0,
        "per_asset_cap": 0,
        "gross_cap": 0,
        "net_cap": 0,
        "drawdown_derisk": 0,
        "correlation_control": 0,
        "inventory_step_cap": 0,
        "inventory_sign_liquidation": 0,
        "hard_risk_off": 0,
    }
    rebalance_count = 0
    trade_count = 0
    pending_target = None

    def record_equity():
        nonlocal peak, hard_risk_off
        peak = max(peak, equity)
        curve.append(equity)
        drawdown = equity / peak - 1.0
        if config["overlay"] and drawdown <= config["drawdown_hard"] and not hard_risk_off:
            hard_risk_off = True
            events["hard_risk_off"] += 1
        return drawdown

    def record_exposure():
        nonlocal peak_gross, peak_net, peak_single, exposure_violations
        gross = float(np.abs(weights).sum())
        net = abs(float(weights.sum()))
        single = float(np.max(np.abs(weights)))
        peak_gross = max(peak_gross, gross)
        peak_net = max(peak_net, net)
        peak_single = max(peak_single, single)
        if (
            gross > config["gross_cap"] + 1e-10
            or net > config["net_cap"] + 1e-10
            or single > config["per_asset_cap"] + 1e-10
        ):
            exposure_violations += 1

    def execute(target):
        nonlocal weights, equity, turnover_total, cost_usd, trade_count
        turnover = float(np.abs(target - weights).sum())
        if turnover > 1e-12:
            charge = equity * turnover * COST_BPS_PER_UNIT_TURNOVER / 10_000.0
            equity -= charge
            cost_usd += charge
            turnover_total += turnover
            trade_count += 1
        weights = target.copy()
        record_equity()
        record_exposure()
        return turnover

    # The fold opens after bar `start` is complete. Its scheduled target is queued
    # now and cannot fill before the following bar's VWAP.
    covariance = trailing_covariance(returns, start, CORRELATION_WINDOW)
    raw = raw_weights(direction[start], strength[start], covariance)
    pending_target = constrained_target(raw, weights, covariance, edge_z[start], 0.0, config, events)
    rebalance_count += 1

    for row in range(start + 1, end + 1):
        # Existing holdings, not target weights, own the move into the execution
        # bar. Marking notionals to the new VWAP makes portfolio weights drift.
        asset_returns = price[row] / price[row - 1] - 1.0
        growth = 1.0 + float(asset_returns @ weights)
        equity *= growth
        weights *= (1.0 + asset_returns) / growth
        drawdown = record_equity()
        record_exposure()

        # This order was fixed after the prior completed bar. Costs are recorded
        # immediately at this VWAP, before drawdown/risk-off is used again.
        if pending_target is not None:
            execute(pending_target)
            pending_target = None
            drawdown = equity / peak - 1.0

        if row == end:
            break

        if hard_risk_off:
            if np.any(weights):
                pending_target = np.zeros(len(ASSETS))
        elif (row - start) % REBALANCE_BARS == 0:
            covariance = trailing_covariance(returns, row, CORRELATION_WINDOW)
            raw = raw_weights(direction[row], strength[row], covariance)
            pending_target = constrained_target(
                raw, weights, covariance, edge_z[row], drawdown, config, events
            )
            rebalance_count += 1

    # Fold accounting always returns to cash at the final VWAP. This forced exit
    # is turnover, is a trade, and can deepen drawdown through its transaction cost.
    if np.any(weights):
        terminal_turnover = execute(np.zeros(len(ASSETS)))

    curve = np.asarray(curve)
    drawdowns = curve / np.maximum.accumulate(curve) - 1.0
    final_return = equity / STARTING_EQUITY_USD - 1.0
    return {
        "ending_equity_usd": float(equity),
        "return": float(final_return),
        "max_drawdown": float(drawdowns.min()),
        "total_turnover": float(turnover_total),
        "terminal_liquidation_turnover": float(terminal_turnover),
        "estimated_cost_usd": float(cost_usd),
        "trade_count": int(trade_count),
        "rebalance_count": int(rebalance_count),
        "peak_gross_exposure": float(peak_gross),
        "peak_abs_net_exposure": float(peak_net),
        "peak_single_asset_exposure": float(peak_single),
        "exposure_limit_violations": int(exposure_violations),
        "cap_and_kill_events": events,
        "hard_risk_off_ending_state": bool(hard_risk_off),
    }


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_report(timestamps, price, profile_center, profile_dispersion, trade_counts, tick_bar_counts):
    returns, direction, strength, edge_z, warmup = causal_signal(price, profile_center, profile_dispersion)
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
            "asset_buy_hold_returns": {
                asset: float(price[end, column] / price[start, column] - 1.0)
                for column, asset in enumerate(ASSETS)
            },
        })

    results = []
    for config in CONFIGURATIONS:
        fold_results = [
            simulate(price, returns, direction, strength, edge_z, fold["start_index"], fold["end_index"], config)
            for fold in folds
        ]
        accepted = (
            all(item["return"] > 0.0 for item in fold_results)
            and min(item["max_drawdown"] for item in fold_results) >= -0.20
            and all(item["exposure_limit_violations"] == 0 for item in fold_results)
        )
        results.append({
            "configuration": config,
            "folds": fold_results,
            "mean_return": float(np.mean([item["return"] for item in fold_results])),
            "positive_folds": int(sum(item["return"] > 0.0 for item in fold_results)),
            "worst_fold_drawdown": float(min(item["max_drawdown"] for item in fold_results)),
            "total_exposure_limit_violations": int(sum(item["exposure_limit_violations"] for item in fold_results)),
            "accept": bool(accepted),
        })
    accepted = [item["configuration"]["name"] for item in results if item["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted) + " passed all three folds after costs, drawdown, and exposure checks."
        if accepted
        else "REJECT: no fixed risk overlay passed all three net-positive folds, the -20% drawdown floor, and exposure checks."
    )
    defensive_accept = next(
        item["accept"] for item in results if item["configuration"]["name"] == "overlay_defensive"
    )
    audit_outcome = (
        "The former overlay_defensive ACCEPT survives the corrected execution accounting."
        if defensive_accept
        else "The former overlay_defensive ACCEPT does not survive the corrected execution accounting."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "five_minute_bars": int(len(timestamps)),
            "raw_trade_counts": trade_counts,
            "completed_300_tick_bar_counts": tick_bar_counts,
            "start": iso_timestamp(timestamps[0]),
            "end": iso_timestamp(timestamps[-1]),
        },
        "protocol": {
            "starting_equity_usd": STARTING_EQUITY_USD,
            "source": "Local BTC/ETH/SOL/HYPE raw trades; execution prices are five-minute trade VWAPs.",
            "profile_causality": "At a five-minute close, profile center and dispersion use only the latest 48 fully completed 300-trade bars whose final print timestamp is at or before that close.",
            "signal": "The fixed cross-sectional score combines 48-bar and 288-bar momentum with displacement from the completed-tick-bar volume-profile center. When its spread is at least 0.25, the highest-scoring asset is long and lowest is short. Overlays receive those signed positions and cannot reverse either sign.",
            "edge_estimate": "Causal 288-bar mean divided by standard error of prior signal-direction times realized one-bar return, clipped to [-2,2]; a fixed gate and nonnegative multiplier scale magnitude only.",
            "execution": "A target decided after completed bar t is queued and executes at bar t+1 VWAP, never at bar t VWAP. Existing holdings own the move into that execution VWAP; the new target owns only subsequent returns. Scheduled target decisions remain 576 bars apart, while a hard-loss decision queues liquidation for the following bar VWAP.",
            "cost_bps_per_unit_one_way_turnover": COST_BPS_PER_UNIT_TURNOVER,
            "starting_inventory": "Every fold starts with $100 cash and zero positions; no state crosses a fold boundary. Every fold liquidates at its final VWAP and includes that exit in turnover, trades, cost, return, and drawdown.",
            "exposure_definition": "Weights are fractions of current equity. Between trades each asset notional is marked by its own return and weights drift; no target is restored for free. Gross=sum(abs(w)), net=abs(sum(w)), and single-asset exposure are recorded and checked both before and after executions. A drifted mark beyond a configured limit counts as a violation rather than causing an unscheduled free rebalance.",
            "volatility_formula": "scale=min(1, target_annual/sqrt(105120)/sqrt(w' Sigma w)), using trailing completed returns.",
            "correlation_formula": "Each magnitude is divided by 1 + k*sum_{j!=i}(abs(corr_ij)*abs(w_j))/gross before volatility and exposure caps.",
            "drawdown_formula": "Every market mark and every immediately post-cost equity point enters the equity curve. Below the soft threshold exposure declines linearly toward a fixed floor; crossing hard drawdown permanently queues liquidation for the next bar VWAP.",
            "inventory_behavior": "Only a scheduled target or hard-risk-off liquidation changes holdings. Same-sign scheduled increases are step-capped, reductions are immediate, and a requested sign flip first targets zero; weights otherwise drift with asset returns.",
            "model_selection": "The baseline and three overlay configurations are a fixed family evaluated unchanged on all three chronological folds; no fold fits or selects parameters.",
            "acceptance_rule": "A configuration passes only if all three chronological folds are positive after all costs including terminal liquidation, worst fold drawdown is no deeper than -20%, and exposure-limit violations equal zero.",
        },
        "folds": folds,
        "results": results,
        "conclusion": conclusion,
        "audited_acceptance": audit_outcome,
    }


def markdown(report):
    lines = [
        "# Profile-Momentum Portfolio Risk Overlay Study",
        "",
        "## Causal design",
        "",
        "- **Data and timing:** local BTC/ETH/SOL/HYPE raw trades. A completed-bar-$t$ target executes no earlier than bar $t+1$ VWAP; old holdings own the move into that execution mark, and the new target earns only subsequent returns. Scheduled target decisions stay 576 bars (two days) apart.",
        "- **Completed profile only:** the profile center $P_i$ and dispersion use the latest 48 fully completed 300-trade bars. A tick bar is admitted only when its final print time is no later than the five-minute decision close.",
        "- **Direction is upstream:** $s_i=0.30\\tanh(z_{48})+0.50\\tanh(z_{288})+0.20\\tanh(\\log(p_i/P_i)/\\sigma_{P,i})$. When the cross-sectional spread is at least 0.25, the top asset is long and the bottom asset short. The overlay can shrink or zero these signed weights, never reverse them.",
        "- **Estimated edge/EV:** $e_i$ is the clipped t-like ratio of the prior 288 bars of signal-direction times realized next-bar return. A fixed edge gate may zero magnitude; multiplier $\\operatorname{clip}(1+\\lambda e_i,0.35,1.35)$ is nonnegative.",
        "- **Volatility target:** $a=\\min[1,(\\sigma_{ann}^*/\\sqrt{105120})/\\sqrt{w^T\\Sigma w}]$ from trailing completed returns; leverage-up is prohibited.",
        "- **Correlation/concentration:** absolute trailing correlation with other held assets reduces each magnitude before explicit single-asset, gross, and absolute-net caps. This conservative control never changes signal direction.",
        "- **Inventory, exposure, and costs:** only scheduled orders or hard-risk-off liquidation trade. Between them each asset notional is marked by its own return, so weights drift rather than being restored to target for free. A drifted limit breach is recorded, not silently repaired. Turnover pays 10 bps per unit; each fold liquidates at its final VWAP and charges that exit.",
        "- **Drawdown/risk-off:** every market mark and immediate post-cost equity point enters MDD and the hard-kill check. A hard breach queues liquidation for the next bar VWAP and the fold then remains in cash. Each fold starts from $100 cash.",
        "",
        "## Fixed family",
        "",
        "| Configuration | Ann. vol target | Asset cap | Gross cap | Abs. net cap | Soft / hard DD | Corr. strength | Edge gate / tilt | Inventory step |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        c = result["configuration"]
        target = "none" if c["annual_volatility_target"] is None else f"{c['annual_volatility_target']:.0%}"
        dd = "none" if c["drawdown_soft"] is None else f"{c['drawdown_soft']:.0%} / {c['drawdown_hard']:.0%}"
        edge = "none" if c["edge_gate"] is None else f"{c['edge_gate']:.2f} / {c['edge_tilt']:.2f}"
        lines.append(
            f"| {c['name']} | {target} | {c['per_asset_cap']:.0%} | {c['gross_cap']:.0%} | "
            f"{c['net_cap']:.0%} | {dd} | {c['correlation_strength']:.2f} | {edge} | "
            f"{c['inventory_step']:.0%} |"
        )
    lines += [
        "",
        "## Three-fold results after costs",
        "",
        "| Configuration | Fold | Period UTC | Return | MDD | Turnover | Terminal liq. | Trades | Cost USD | Peak gross | Peak abs net | Peak asset | Limit violations | Decision |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in report["results"]:
        for fold, metrics in zip(report["folds"], result["folds"]):
            fold_pass = metrics["return"] > 0 and metrics["max_drawdown"] >= -0.20 and metrics["exposure_limit_violations"] == 0
            lines.append(
                f"| {result['configuration']['name']} | {fold['fold']} | {fold['start'][:10]} to {fold['end'][:10]} | "
                f"{metrics['return']:.2%} | {metrics['max_drawdown']:.2%} | {metrics['total_turnover']:.2f} | "
                f"{metrics['terminal_liquidation_turnover']:.2f} | {metrics['trade_count']} | "
                f"${metrics['estimated_cost_usd']:.2f} | {metrics['peak_gross_exposure']:.2f} | "
                f"{metrics['peak_abs_net_exposure']:.2f} | {metrics['peak_single_asset_exposure']:.2f} | "
                f"{metrics['exposure_limit_violations']} | {'PASS' if fold_pass else 'FAIL'} |"
            )
    lines += ["", "## Cap and kill events", ""]
    for result in report["results"]:
        lines.append(f"### {result['configuration']['name']}")
        lines.append("")
        lines.append("| Fold | Vol target | Asset cap | Gross cap | Net cap | DD de-risk | Correlation | Inventory step | Sign liquidations | Hard kill |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fold, metrics in zip(report["folds"], result["folds"]):
            e = metrics["cap_and_kill_events"]
            lines.append(
                f"| {fold['fold']} | {e['volatility_target']} | {e['per_asset_cap']} | {e['gross_cap']} | "
                f"{e['net_cap']} | {e['drawdown_derisk']} | {e['correlation_control']} | "
                f"{e['inventory_step_cap']} | {e['inventory_sign_liquidation']} | {e['hard_risk_off']} |"
            )
        lines.append("")
    lines += [
        "## Acceptance decision",
        "",
        "A fixed configuration is accepted only when all three folds are positive after costs, worst-fold drawdown is at least -20%, and every explicit exposure check records zero violations.",
        "",
        report["conclusion"],
        "",
        report["audited_acceptance"],
        "",
    ]
    return "\n".join(lines)


def main():
    data = load_market_data()
    report = build_report(*data)
    (HERE / "profile_risk_overlay_study.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "PROFILE_RISK_OVERLAY_STUDY.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "configurations": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
