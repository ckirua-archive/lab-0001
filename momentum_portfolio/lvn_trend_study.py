#!/usr/bin/env python3
"""Causal 300-tick LVN pullback/recovery study under HMA/EWMA trend permission."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stink-quoter"))

from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import InfoBars, build_tick_bars
from stink_quoter.strategy.profile import profile_from_info_bars

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
FIVE_MINUTES = 300
TICK_BAR_TRADES = 300
REBALANCE_BARS = 24
FAST_HMA_BARS = 48
SLOW_EWMA_SPAN = 192
SLOPE_LAG_BARS = 24
PERSISTENCE_STEPS = 3
RECOVERY_WINDOW_BARS = 12
FLOW_WINDOW_BARS = 3
FLOW_THRESHOLD = 0.05
ATR_BIN_MULTIPLIER = 0.50
TOP_HVN = 4
COST_BPS_PER_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_TURNOVER / 10_000.0

CONFIGURATIONS = tuple(
    {
        "name": f"lvn_{lookback}tickbars_{rule}_{'flow' if flow else 'noflow'}",
        "profile_lookback_tick_bars": lookback,
        "proximity_atr_bins": proximity,
        "recovery_atr_bins": recovery,
        "require_positive_flow": flow,
    }
    for lookback in (48, 96)
    for rule, proximity, recovery in (("tight", 0.50, 0.50), ("wide_strong", 1.00, 1.00))
    for flow in (False, True)
)


def iso_timestamp(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def aggregate_five_minute(trades) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build raw-trade five-minute VWAP, volume, and aggressor imbalance."""
    bucket = (trades.ts // FIVE_MINUTES).astype(np.int64) * FIVE_MINUTES
    timestamps, starts = np.unique(bucket, return_index=True)
    volume = np.add.reduceat(trades.volume, starts)
    value = np.add.reduceat(trades.price * trades.volume, starts)
    signed = np.add.reduceat(
        trades.volume * np.where(trades.side == "b", 1.0, -1.0), starts
    )
    return timestamps, value / volume, volume, signed / volume


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[InfoBars]]:
    """Load each local trade tape once and build both required bar types."""
    raw = []
    tick_bars = []
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        raw.append(aggregate_five_minute(trades))
        tick_bars.append(build_tick_bars(trades, TICK_BAR_TRADES))
    timestamps = raw[0][0]
    for asset_timestamps, *_ in raw[1:]:
        timestamps = np.intersect1d(timestamps, asset_timestamps)
    price, volume, flow = [], [], []
    for asset_timestamps, asset_price, asset_volume, asset_flow in raw:
        indices = np.searchsorted(asset_timestamps, timestamps)
        price.append(asset_price[indices])
        volume.append(asset_volume[indices])
        flow.append(asset_flow[indices])
    return (
        timestamps,
        np.column_stack(price),
        np.column_stack(volume),
        np.column_stack(flow),
        tick_bars,
    )


def weighted_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    weights = np.arange(1.0, period + 1.0)
    result = np.full(values.shape, np.nan, dtype=float)
    for asset in range(values.shape[1]):
        result[period - 1 :, asset] = np.convolve(
            values[:, asset], weights[::-1] / weights.sum(), mode="valid"
        )
    return result


def hull_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    half = weighted_moving_average(values, period // 2)
    full = weighted_moving_average(values, period)
    composite = 2.0 * half - full
    root = int(np.sqrt(period))
    result = np.full_like(values, np.nan)
    weights = np.arange(1.0, root + 1.0)
    for asset in range(values.shape[1]):
        valid = np.flatnonzero(np.isfinite(composite[:, asset]))
        if valid.size:
            first = int(valid[0])
            result[first + root - 1 :, asset] = np.convolve(
                composite[first:, asset], weights[::-1] / weights.sum(), mode="valid"
            )
    return result


def ewma(values: np.ndarray, span: int) -> np.ndarray:
    """Trailing recursive EWMA initialized from the first observation."""
    alpha = 2.0 / (span + 1.0)
    result = np.empty_like(values, dtype=float)
    result[0] = values[0]
    for index in range(1, len(values)):
        result[index] = alpha * values[index] + (1.0 - alpha) * result[index - 1]
    return result


def trailing_mean_inclusive(values: np.ndarray, window: int) -> np.ndarray:
    total = np.vstack((np.zeros(values.shape[1]), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan)
    result[window - 1 :] = (total[window:] - total[:-window]) / window
    return result


def trend_states(price: np.ndarray) -> dict[str, np.ndarray]:
    """Persistent upward HMA/EWMA state; no average-to-average comparison."""
    log_price = np.log(price)
    hma = hull_moving_average(log_price, FAST_HMA_BARS)
    slow = ewma(log_price, SLOW_EWMA_SPAN)
    hma_lag = np.roll(hma, SLOPE_LAG_BARS, axis=0)
    slow_lag = np.roll(slow, SLOPE_LAG_BARS, axis=0)
    current = (
        (log_price > hma)
        & (log_price > slow)
        & (hma > hma_lag)
        & (slow > slow_lag)
    )
    current[:SLOPE_LAG_BARS] = False
    persistent = current.copy()
    for step in range(1, PERSISTENCE_STEPS):
        lag = step * REBALANCE_BARS
        lagged = np.roll(current, lag, axis=0)
        lagged[:lag] = False
        persistent &= lagged
    return {"current": current, "persistent": persistent, "hma": hma, "ewma": slow}


def fold_definitions(timestamps: np.ndarray) -> list[dict]:
    hma_warmup = FAST_HMA_BARS + int(np.sqrt(FAST_HMA_BARS)) - 2
    warmup = max(hma_warmup, SLOW_EWMA_SPAN, RECOVERY_WINDOW_BARS)
    warmup += (PERSISTENCE_STEPS - 1) * REBALANCE_BARS
    boundaries = np.linspace(warmup, len(timestamps) - 2, 4, dtype=int)
    return [
        {
            "fold": number + 1,
            "start_index": int(boundaries[number]),
            "end_index": int(boundaries[number + 1]),
            "start_ts": int(timestamps[boundaries[number]]),
            "end_ts": int(timestamps[boundaries[number + 1]]),
            "start": iso_timestamp(int(timestamps[boundaries[number]])),
            "end": iso_timestamp(int(timestamps[boundaries[number + 1]])),
        }
        for number in range(3)
    ]


def study_decisions(folds: list[dict]) -> np.ndarray:
    indices = []
    for fold in folds:
        decision = fold["start_index"]
        while decision + 1 < fold["end_index"]:
            indices.append(decision)
            decision += REBALANCE_BARS
    return np.asarray(sorted(set(indices)), dtype=np.int64)


def build_profile_cache(
    timestamps: np.ndarray,
    tick_bars: list[InfoBars],
    decisions: np.ndarray,
    lookback: int,
) -> dict:
    """Build profiles only from 300-tick bars completed before each decision close."""
    shape = (len(timestamps), len(ASSETS))
    bins = np.full(shape, np.nan)
    completed_counts = np.zeros(shape, dtype=np.int64)
    levels: dict[tuple[int, int], np.ndarray] = {}
    for asset, info in enumerate(tick_bars):
        ranges = info.high - info.low
        range_total = np.concatenate(([0.0], np.cumsum(ranges)))
        for decision in decisions:
            decision_close = int(timestamps[decision]) + FIVE_MINUTES
            end = int(np.searchsorted(info.end_ts, decision_close, side="left"))
            start = max(0, end - lookback)
            completed_counts[decision, asset] = end - start
            if end - start < lookback:
                continue
            atr = float((range_total[end] - range_total[start]) / lookback)
            typical_scale = float(np.mean(info.typical[start:end]))
            bin_size = max(atr * ATR_BIN_MULTIPLIER, typical_scale * 1e-6)
            profile = profile_from_info_bars(
                info,
                end,
                lookback_bars=lookback,
                bin_size=bin_size,
                top_hvn=TOP_HVN,
            )
            if profile.lvn_idx.size:
                candidate = profile.bin_centers[profile.lvn_idx]
                observed_low = float(np.min(info.typical[start:end]))
                observed_high = float(np.max(info.typical[start:end]))
                candidate = np.unique(candidate[(candidate >= observed_low) & (candidate <= observed_high)])
            else:
                candidate = np.empty(0, dtype=float)
            bins[decision, asset] = bin_size
            levels[(int(decision), asset)] = candidate
    return {"bin_size": bins, "completed_counts": completed_counts, "levels": levels}


def profile_recoveries(
    price: np.ndarray,
    flow_mean: np.ndarray,
    decisions: np.ndarray,
    cache: dict,
    config: dict,
) -> tuple[np.ndarray, dict]:
    """Require an above-LVN approach, a near-LVN contact, and a later recovery."""
    trigger = np.zeros(price.shape, dtype=bool)
    profile_available = 0
    lvn_available = 0
    price_path_eligible = 0
    flow_pass = 0
    for decision in decisions:
        first = max(0, int(decision) - RECOVERY_WINDOW_BARS)
        for asset in range(price.shape[1]):
            bin_size = cache["bin_size"][decision, asset]
            if not np.isfinite(bin_size):
                continue
            profile_available += 1
            levels = cache["levels"].get((int(decision), asset), np.empty(0))
            if not len(levels):
                continue
            lvn_available += 1
            history = price[first:decision, asset]
            recovered = False
            for level in levels:
                proximity = config["proximity_atr_bins"] * bin_size
                recovery = config["recovery_atr_bins"] * bin_size
                contacts = np.flatnonzero(np.abs(history - level) <= proximity)
                for contact in contacts:
                    if contact > 0 and np.max(history[:contact]) >= level + recovery:
                        if price[decision, asset] >= level + recovery:
                            recovered = True
                            break
                if recovered:
                    break
            if not recovered:
                continue
            price_path_eligible += 1
            positive_flow = bool(flow_mean[decision, asset] >= FLOW_THRESHOLD)
            flow_pass += int(positive_flow)
            if not config["require_positive_flow"] or positive_flow:
                trigger[decision, asset] = True
    slots = int(len(decisions) * price.shape[1])
    coverage = {
        "decision_asset_slots": slots,
        "complete_profile_slots": profile_available,
        "complete_profile_coverage": profile_available / slots if slots else 0.0,
        "slots_with_lvn": lvn_available,
        "lvn_coverage": lvn_available / slots if slots else 0.0,
        "price_path_recoveries": price_path_eligible,
        "recoveries_with_positive_flow": flow_pass,
        "final_entry_triggers": int(np.sum(trigger)),
    }
    return trigger, coverage


def max_drawdown(curve: list[float]) -> float:
    values = np.asarray(curve, dtype=float)
    return float(np.min(values / np.maximum.accumulate(values) - 1.0))


def simulate_fold(
    price: np.ndarray,
    trend: dict[str, np.ndarray],
    entries: np.ndarray,
    start: int,
    end: int,
) -> dict:
    """Run one fold from cash; decisions execute at the next five-minute VWAP."""
    weights = np.zeros(price.shape[1], dtype=float)
    equity = 1.0
    curve = [equity]
    turnover = 0.0
    decisions = 0
    weight_changes = 0
    entries_count = 0
    exits_to_cash = 0
    decision = start
    execution = decision + 1
    while execution < end:
        decisions += 1
        held = weights > 1e-12
        survivors = held & trend["current"][decision]
        new_entries = (~held) & trend["persistent"][decision] & entries[decision]
        active = survivors | new_entries
        desired = np.zeros_like(weights)
        if np.any(active):
            desired[active] = 1.0 / int(np.sum(active))
        entries_count += int(np.sum(new_entries))
        if np.any(held) and not np.any(active):
            exits_to_cash += 1
        trade_turnover = float(np.abs(desired - weights).sum())
        if trade_turnover > 1e-12:
            equity *= 1.0 - COST_RATE * trade_turnover
            turnover += trade_turnover
            weight_changes += 1
            curve.append(equity)
        weights = desired
        next_execution = min(execution + REBALANCE_BARS, end)
        interval_start = equity
        for mark in range(execution + 1, next_execution + 1):
            asset_returns = price[mark] / price[execution] - 1.0
            curve.append(interval_start * (1.0 + float(np.dot(weights, asset_returns))))
        equity = curve[-1]
        full_asset_returns = price[next_execution] / price[execution] - 1.0
        gross_portfolio_return = 1.0 + float(np.dot(weights, full_asset_returns))
        if gross_portfolio_return > 0.0:
            weights = weights * (1.0 + full_asset_returns) / gross_portfolio_return
        decision += REBALANCE_BARS
        execution = next_execution
    closing_turnover = float(np.abs(weights).sum())
    if closing_turnover > 1e-12:
        equity *= 1.0 - COST_RATE * closing_turnover
        turnover += closing_turnover
        weight_changes += 1
        curve.append(equity)
    return {
        "return": float(equity - 1.0),
        "max_drawdown": max_drawdown(curve),
        "turnover": float(turnover),
        "turnover_cost_rate_sum": float(COST_RATE * turnover),
        "decision_rebalances": decisions,
        "weight_change_events": weight_changes,
        "entry_asset_events": entries_count,
        "risk_off_to_cash_events": exits_to_cash,
    }


def build_study() -> dict:
    timestamps, price, volume, flow, tick_bars = load_data()
    folds = fold_definitions(timestamps)
    decisions = study_decisions(folds)
    trend = trend_states(price)
    flow_mean = trailing_mean_inclusive(flow, FLOW_WINDOW_BARS)
    caches = {
        lookback: build_profile_cache(timestamps, tick_bars, decisions, lookback)
        for lookback in sorted({c["profile_lookback_tick_bars"] for c in CONFIGURATIONS})
    }
    rows = []
    for config in CONFIGURATIONS:
        cache = caches[config["profile_lookback_tick_bars"]]
        recoveries, coverage = profile_recoveries(
            price, flow_mean, decisions, cache, config
        )
        results = [
            simulate_fold(price, trend, recoveries, fold["start_index"], fold["end_index"])
            for fold in folds
        ]
        returns = [result["return"] for result in results]
        drawdowns = [result["max_drawdown"] for result in results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        rows.append(
            {
                "configuration": dict(config),
                "profile_feature_coverage": coverage,
                "folds": results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "total_turnover": float(sum(result["turnover"] for result in results)),
                "total_entry_asset_events": int(sum(result["entry_asset_events"] for result in results)),
                "total_weight_change_events": int(sum(result["weight_change_events"] for result in results)),
                "accept": bool(accepted),
            }
        )
    accepted_names = [row["configuration"]["name"] for row in rows if row["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed all three folds after costs."
        if accepted_names
        else "REJECT: no fixed LVN trend configuration passed all three folds after costs."
    )
    tick_summary = {
        asset: {
            "complete_300_tick_bars": int(len(info)),
            "first_end": iso_timestamp(int(info.end_ts[0])) if len(info) else None,
            "last_end": iso_timestamp(int(info.end_ts[-1])) if len(info) else None,
        }
        for asset, info in zip(ASSETS, tick_bars)
    }
    return {
        "data": {
            "assets": list(ASSETS),
            "common_five_minute_bars": int(len(timestamps)),
            "start_ts": int(timestamps[0]),
            "end_ts": int(timestamps[-1]),
            "start": iso_timestamp(int(timestamps[0])),
            "end": iso_timestamp(int(timestamps[-1])),
            "tick_bars": tick_summary,
        },
        "protocol": {
            "source": "Local Kraken raw trades loaded with load_trades(..., source='local'); each tape is independently aggregated to raw-trade five-minute VWAP/volume/aggressor flow and complete 300-trade bars.",
            "profile_construction": "For a five-minute decision bar t, only 300-trade bars with end_ts strictly earlier than t's close are eligible. The most recent fixed lookback is profiled by typical price and base volume with profile_from_info_bars. Bin width is 0.50 times that same completed window's mean high-low range (with only a numerical price-scale floor). LVNs are profile local minima/inter-HVN valleys inside the observed typical-price span; padded edge levels are removed.",
            "profile_mapping": "Every contributing 300-tick bar is complete before the close of the later five-minute decision bar. No partial tick bar or profile from a later decision is used.",
            "profile_entry": "Within the preceding 12 completed five-minute VWAP bars, price must first be above an LVN by the configured recovery distance, then trade within the configured proximity band around it; decision-bar VWAP must subsequently finish at least the recovery distance above that LVN. Flow variants additionally require the trailing three-bar signed aggressor imbalance to be at least +0.05.",
            "trend_permission": "Long entry requires price above a trailing 48-bar HMA and a trailing recursive 192-bar EWMA, with each average's own 24-bar slope positive for the current and prior two 24-bar decision steps. No HMA/EWMA comparison or crossover is calculated. Existing positions may remain while the non-persistent current upward state holds.",
            "execution": "Signals use completed decision bar t or earlier data and execute no earlier than raw five-minute VWAP at t+1. Portfolios rebalance at most every 24 bars (two hours). Incumbents are retained without a fresh LVN trigger while current trend remains valid; loss of current trend exits that asset, and no active assets means 100% cash.",
            "portfolio": "Long-only equal weight across surviving incumbents and new qualifying entries; no leverage. Each chronological fold starts from cash and force-closes at its end.",
            "cost_bps_per_unit_one_way_turnover": COST_BPS_PER_TURNOVER,
            "folds": 3,
            "selection": "All eight configurations were fixed as the Cartesian family of two profile lookbacks, two proximity/recovery rules, and optional flow confirmation before evaluation; no fold-specific fitting or selection is performed.",
            "acceptance_rule": "Accept only if all three chronological fold returns are positive after 10 bps per unit one-way turnover and worst fold maximum drawdown is no deeper than -20%.",
        },
        "fixed_constants": {
            "five_minute_seconds": FIVE_MINUTES,
            "tick_bar_trades": TICK_BAR_TRADES,
            "rebalance_bars": REBALANCE_BARS,
            "fast_hma_bars": FAST_HMA_BARS,
            "slow_ewma_span": SLOW_EWMA_SPAN,
            "slope_lag_bars": SLOPE_LAG_BARS,
            "persistence_steps": PERSISTENCE_STEPS,
            "recovery_window_bars": RECOVERY_WINDOW_BARS,
            "flow_window_bars": FLOW_WINDOW_BARS,
            "flow_threshold": FLOW_THRESHOLD,
            "atr_bin_multiplier": ATR_BIN_MULTIPLIER,
            "top_hvn": TOP_HVN,
        },
        "folds": folds,
        "rows": rows,
        "conclusion": conclusion,
    }


def markdown_report(study: dict) -> str:
    protocol = study["protocol"]
    lines = [
        "# Causal LVN Trend Study",
        "",
        "## Objective",
        "",
        "Test whether causal low-volume-node (LVN) location and recovery improves a persistent multi-timeframe raw-trade momentum program. HMA/EWMA upward state remains the trend permission layer; LVNs only time pullback/recovery entries. No moving-average crossover is used.",
        "",
        "## Data, profile construction, and causality",
        "",
        f"- Universe: {', '.join(study['data']['assets'])}. Dataset: {study['data']['common_five_minute_bars']} common five-minute bars from {study['data']['start']} through {study['data']['end']}.",
        f"- Source: {protocol['source']}",
        f"- Profile construction: {protocol['profile_construction']}",
        f"- Causal mapping: {protocol['profile_mapping']}",
        "- Complete 300-tick bars by asset: " + ", ".join(f"{asset} {details['complete_300_tick_bars']:,}" for asset, details in study["data"]["tick_bars"].items()) + ".",
        "",
        "## Fixed signal and portfolio protocol",
        "",
        f"- Trend: {protocol['trend_permission']}",
        f"- LVN recovery: {protocol['profile_entry']}",
        f"- Execution and restraint: {protocol['execution']}",
        f"- Portfolio: {protocol['portfolio']}",
        f"- Costs: {protocol['cost_bps_per_unit_one_way_turnover']:.0f} bps per unit of one-way absolute weight change, including entries, reallocations, exits, and each forced fold close.",
        f"- Evaluation: {protocol['selection']}",
        "",
        "## Fixed configurations",
        "",
        "| Configuration | Profile lookback | Proximity | Recovery | Flow confirmation |",
        "|---|---:|---:|---:|---|",
    ]
    for row in study["rows"]:
        config = row["configuration"]
        lines.append(
            f"| {config['name']} | {config['profile_lookback_tick_bars']} × 300-tick bars | {config['proximity_atr_bins']:.2f} ATR-bin widths | {config['recovery_atr_bins']:.2f} ATR-bin widths | {'3-bar flow ≥ +0.05' if config['require_positive_flow'] else 'none'} |"
        )
    lines += [
        "",
        "## Chronological folds",
        "",
        "| Fold | Starts from cash | Forced-close bar |",
        "|---|---|---|",
    ]
    for fold in study["folds"]:
        lines.append(f"| {fold['fold']} | {fold['start']} | {fold['end']} |")
    lines += [
        "",
        "## Profile feature coverage",
        "",
        "Coverage is measured only at scheduled decision/asset slots used by the three folds. A complete profile has the full configured number of already-completed 300-tick bars. `LVN slots` additionally require at least one non-edge LVN. Recoveries are price-path events before optional flow filtering.",
        "",
        "| Configuration | Complete profiles | LVN slots | Price-path recoveries | Positive-flow recoveries | Final triggers |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in study["rows"]:
        coverage = row["profile_feature_coverage"]
        lines.append(
            f"| {row['configuration']['name']} | {coverage['complete_profile_slots']}/{coverage['decision_asset_slots']} ({coverage['complete_profile_coverage']:.1%}) | {coverage['slots_with_lvn']} ({coverage['lvn_coverage']:.1%}) | {coverage['price_path_recoveries']} | {coverage['recoveries_with_positive_flow']} | {coverage['final_entry_triggers']} |"
        )
    lines += [
        "",
        "## Results after turnover costs",
        "",
        "| Configuration | Fold 1 return / MDD / turnover / entries | Fold 2 return / MDD / turnover / entries | Fold 3 return / MDD / turnover / entries | Mean return | Positive folds | Worst MDD | Total turnover | Weight changes | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in study["rows"]:
        folds = " | ".join(
            f"{fold['return']:.2%} / {fold['max_drawdown']:.2%} / {fold['turnover']:.2f}x / {fold['entry_asset_events']}"
            for fold in row["folds"]
        )
        lines.append(
            f"| {row['configuration']['name']} | {folds} | {row['mean_return']:.2%} | {row['positive_folds']}/3 | {row['worst_fold_drawdown']:.2%} | {row['total_turnover']:.2f}x | {row['total_weight_change_events']} | {'ACCEPT' if row['accept'] else 'REJECT'} |"
        )
    lines += [
        "",
        "## Acceptance decision",
        "",
        protocol["acceptance_rule"],
        "",
        f"**{study['conclusion']}**",
        "",
        "Every fold return and drawdown above is net of the stated turnover charge. Turnover, entries, weight-change counts, and risk-off-to-cash events for every fold remain in the companion JSON for auditability.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    study = build_study()
    (HERE / "lvn_trend_study.json").write_text(json.dumps(study, indent=2) + "\n")
    (HERE / "LVN_TREND_STUDY.md").write_text(markdown_report(study))
    print(json.dumps(study, indent=2))


if __name__ == "__main__":
    main()
