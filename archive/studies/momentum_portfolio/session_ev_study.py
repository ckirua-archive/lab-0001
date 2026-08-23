#!/usr/bin/env python3
"""Causal UTC-session EV scaling of a fixed 300-tick profile-momentum signal."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stink-quoter"))

from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import build_volume_profile

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
SESSIONS = ("asia", "europe", "us", "overnight")
TICK_BAR_TRADES = 300
PROFILE_BARS = 48
PROFILE_BAND_BPS = 30.0
BAR_SECONDS = 300
REBALANCE_BARS = 12
MOMENTUM_HORIZONS = (12, 48, 144)
FLOW_BARS = 12
SHRINKAGE_PRIOR_SAMPLES = 40
RISK_OFF_Z = 1.2815515655446004  # Fixed one-sided 80% lower bound.
COST_BPS_PER_UNIT_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_UNIT_TURNOVER / 10_000.0
INITIAL_EQUITY = 100.0
MAX_GROSS_EXPOSURE = 0.75
MAX_ASSET_EXPOSURE = 0.75
VARIANTS = ("no_session_scaling", "shrinkage_session_scaling", "session_risk_off")


def iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()


def session_name(ts: int | float) -> str:
    hour = datetime.fromtimestamp(float(ts), tz=timezone.utc).hour
    if hour < 8:
        return "asia"
    if hour < 13:
        return "europe"
    if hour < 21:
        return "us"
    return "overnight"


def aggregate_five_minute(trades):
    bucket = (np.asarray(trades.ts, dtype=np.int64) // BAR_SECONDS) * BAR_SECONDS
    timestamps, first = np.unique(bucket, return_index=True)
    volume = np.add.reduceat(np.asarray(trades.volume, dtype=float), first)
    price_volume = np.add.reduceat(
        np.asarray(trades.price, dtype=float) * np.asarray(trades.volume, dtype=float), first
    )
    signed_volume = np.add.reduceat(
        np.asarray(trades.volume, dtype=float)
        * np.where(np.asarray(trades.side) == "b", 1.0, -1.0),
        first,
    )
    return timestamps, price_volume / volume, volume, signed_volume / volume


def profile_proximity(common_ts: np.ndarray, price: np.ndarray, info) -> np.ndarray:
    """Use only 300-trade bars completed before each five-minute decision close."""
    eligible = np.zeros(len(common_ts), dtype=bool)
    completed_counts = np.searchsorted(info.end_ts, common_ts + BAR_SECONDS, side="left")
    typical = np.asarray(info.typical, dtype=float)
    volumes = np.asarray(info.volume, dtype=float)
    ranges = np.asarray(info.high - info.low, dtype=float)
    for row, end in enumerate(completed_counts):
        end = int(end)
        if end < PROFILE_BARS:
            continue
        start = end - PROFILE_BARS
        mean_range = float(np.mean(ranges[start:end]))
        # Relative floor avoids the module's $1 floor overwhelming low-priced HYPE.
        bin_size = max(0.25 * mean_range, float(price[row]) * 1e-6, np.finfo(float).eps)
        profile = build_volume_profile(
            typical[start:end], volumes[start:end], bin_size=bin_size, top_hvn=3
        )
        node_indices = np.unique(np.concatenate((profile.hvn_idx, profile.lvn_idx)))
        if node_indices.size:
            nodes = profile.bin_centers[node_indices]
            eligible[row] = bool(
                np.min(np.abs(float(price[row]) / nodes - 1.0))
                <= PROFILE_BAND_BPS * 1e-4
            )
    return eligible


def load_market():
    raw = []
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        bars = aggregate_five_minute(trades)
        info = build_tick_bars(trades, TICK_BAR_TRADES)
        raw.append((bars, info))

    common_ts = raw[0][0][0]
    for (timestamps, *_), _info in raw[1:]:
        common_ts = np.intersect1d(common_ts, timestamps)

    prices, volumes, flows, profile_flags = [], [], [], []
    for (timestamps, price, volume, flow), info in raw:
        index = np.searchsorted(timestamps, common_ts)
        aligned_price = price[index]
        prices.append(aligned_price)
        volumes.append(volume[index])
        flows.append(flow[index])
        profile_flags.append(profile_proximity(common_ts, aligned_price, info))
    return (
        common_ts,
        np.column_stack(prices),
        np.column_stack(volumes),
        np.column_stack(flows),
        np.column_stack(profile_flags),
    )


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    result = np.full_like(values, np.nan, dtype=float)
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result[window - 1 :] = (cumulative[window:] - cumulative[:-window]) / window
    return result


def fixed_signal(price: np.ndarray, flow: np.ndarray, profile_ok: np.ndarray) -> np.ndarray:
    """Return the selected asset, or -1 for cash, at every completed bar."""
    log_price = np.log(price)
    momentum = []
    for horizon in MOMENTUM_HORIZONS:
        value = np.full_like(log_price, np.nan)
        value[horizon:] = log_price[horizon:] - log_price[:-horizon]
        momentum.append(value)
    flow_state = rolling_mean(flow, FLOW_BARS)
    selected = np.full(len(price), -1, dtype=np.int64)
    for row in range(max(MOMENTUM_HORIZONS), len(price)):
        eligible = profile_ok[row] & (flow_state[row] >= 0.0)
        for value in momentum:
            eligible &= value[row] > 0.0
        if eligible.any():
            score = sum(value[row] / math.sqrt(horizon) for value, horizon in zip(momentum, MOMENTUM_HORIZONS))
            score = np.where(eligible, score, -np.inf)
            selected[row] = int(np.argmax(score))
    return selected


def opportunity_rows(
    timestamps: np.ndarray,
    price: np.ndarray,
    selected: np.ndarray,
    decision_rows: np.ndarray,
):
    observations = []
    for decision in decision_rows:
        decision = int(decision)
        asset = int(selected[decision])
        exit_row = decision + 1 + REBALANCE_BARS
        if asset < 0 or exit_row >= len(price):
            continue
        gross_return = float(price[exit_row, asset] / price[decision + 1, asset] - 1.0)
        # A standardized round-trip makes the opportunity EV comparable across sessions.
        net_unit_return = gross_return - 2.0 * COST_RATE
        observations.append(
            {
                "decision_row": decision,
                "matures_row": exit_row,
                "session": session_name(timestamps[decision] + BAR_SECONDS),
                "net_unit_return": net_unit_return,
            }
        )
    return observations


def sample_stats(values: list[float]) -> dict:
    count = len(values)
    if not count:
        return {"sample_count": 0, "mean": None, "standard_deviation": None, "standard_error": None}
    array = np.asarray(values, dtype=float)
    std = float(np.std(array, ddof=1)) if count > 1 else 0.0
    return {
        "sample_count": count,
        "mean": float(np.mean(array)),
        "standard_deviation": std,
        "standard_error": float(std / math.sqrt(count)),
    }


def frozen_estimates(observations: list[dict], fold_start: int) -> dict:
    prior = [item for item in observations if item["matures_row"] <= fold_start]
    global_stats = sample_stats([item["net_unit_return"] for item in prior])
    estimates = {}
    for session in SESSIONS:
        local = [item["net_unit_return"] for item in prior if item["session"] == session]
        local_stats = sample_stats(local)
        n = local_stats["sample_count"]
        global_mean = global_stats["mean"] if global_stats["mean"] is not None else 0.0
        global_std = global_stats["standard_deviation"] if global_stats["standard_deviation"] is not None else 0.0
        local_mean = local_stats["mean"] if local_stats["mean"] is not None else global_mean
        local_std = local_stats["standard_deviation"] if local_stats["standard_deviation"] is not None else global_std
        weight = n / (n + SHRINKAGE_PRIOR_SAMPLES)
        estimate = weight * local_mean + (1.0 - weight) * global_mean
        variance = (
            weight * local_std**2
            + (1.0 - weight) * global_std**2
            + weight * (1.0 - weight) * (local_mean - global_mean) ** 2
        )
        effective_count = max(1.0, n + (1.0 - weight) * global_stats["sample_count"])
        standard_error = math.sqrt(max(variance, 0.0) / effective_count)
        z_score = estimate / max(standard_error, 1e-12)
        probability_positive = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))
        scale = float(np.clip(0.25 + 0.75 * probability_positive, 0.25, 1.0))
        lower_bound = estimate - RISK_OFF_Z * standard_error
        estimates[session] = {
            "session_sample_count": n,
            "session_raw_ev": local_stats["mean"],
            "global_sample_count": global_stats["sample_count"],
            "global_ev": global_stats["mean"],
            "shrinkage_weight_on_session": weight,
            "shrunk_ev": estimate,
            "shrunk_return_standard_deviation": math.sqrt(max(variance, 0.0)),
            "shrunk_standard_error": standard_error,
            "lower_80pct_bound": lower_bound,
            "probability_ev_positive": probability_positive,
            "scaling_multiplier": scale,
            "risk_off": bool(lower_bound <= 0.0),
        }
    return {"global": global_stats, "sessions": estimates}


def variant_multiplier(variant: str, estimate: dict) -> float:
    if variant == "no_session_scaling":
        return 1.0
    if variant == "shrinkage_session_scaling":
        return float(estimate["scaling_multiplier"])
    if variant == "session_risk_off":
        return 0.0 if estimate["risk_off"] else float(estimate["scaling_multiplier"])
    raise ValueError(variant)


def empty_session_metrics() -> dict:
    return {
        "return_factor": 1.0,
        "curve": [1.0],
        "bars": 0,
        "exposure_bars": 0,
        "decision_count": 0,
        "active_signal_decisions": 0,
        "positioned_decisions": 0,
        "turnover": 0.0,
        "trade_count": 0,
        "scale_sum": 0.0,
    }


def apply_session_factor(metrics: dict, factor: float) -> None:
    metrics["return_factor"] *= factor
    metrics["curve"].append(metrics["return_factor"])


def simulate_fold(
    timestamps: np.ndarray,
    price: np.ndarray,
    selected: np.ndarray,
    decision_rows: np.ndarray,
    start: int,
    end: int,
    variant: str,
    estimates: dict,
) -> dict:
    decision_by_execution = {int(row) + 1: int(row) for row in decision_rows if start <= int(row) + 1 < end}
    weights = np.zeros(price.shape[1], dtype=float)
    equity = INITIAL_EQUITY
    curve = [equity]
    turnover_total = 0.0
    cost_paid = 0.0
    trade_count = 0
    session_metrics = {name: empty_session_metrics() for name in SESSIONS}

    for row in range(start, end):
        decision = decision_by_execution.get(row)
        if decision is not None:
            decision_session = session_name(timestamps[decision] + BAR_SECONDS)
            metrics = session_metrics[decision_session]
            metrics["decision_count"] += 1
            asset = int(selected[decision])
            target = np.zeros_like(weights)
            scale = variant_multiplier(variant, estimates["sessions"][decision_session])
            metrics["scale_sum"] += scale
            if asset >= 0:
                metrics["active_signal_decisions"] += 1
                target[asset] = min(MAX_ASSET_EXPOSURE, MAX_GROSS_EXPOSURE) * scale
                if target[asset] > 0.0:
                    metrics["positioned_decisions"] += 1
            turnover = float(np.sum(np.abs(target - weights)))
            if turnover > 1e-12:
                fee = equity * turnover * COST_RATE
                equity -= fee
                cost_paid += fee
                turnover_total += turnover
                trade_count += 1
                metrics["turnover"] += turnover
                metrics["trade_count"] += 1
                apply_session_factor(metrics, 1.0 - turnover * COST_RATE)
                curve.append(equity)
            weights = target

        bar_session = session_name(timestamps[row])
        metrics = session_metrics[bar_session]
        metrics["bars"] += 1
        metrics["exposure_bars"] += int(float(np.sum(np.abs(weights))) > 1e-12)
        next_return = price[row + 1] / price[row] - 1.0
        factor = 1.0 + float(np.dot(weights, next_return))
        equity *= factor
        apply_session_factor(metrics, factor)
        curve.append(equity)

    closing_turnover = float(np.sum(np.abs(weights)))
    if closing_turnover > 1e-12:
        close_session = session_name(timestamps[end])
        metrics = session_metrics[close_session]
        fee = equity * closing_turnover * COST_RATE
        equity -= fee
        cost_paid += fee
        turnover_total += closing_turnover
        trade_count += 1
        metrics["turnover"] += closing_turnover
        metrics["trade_count"] += 1
        apply_session_factor(metrics, 1.0 - closing_turnover * COST_RATE)
        curve.append(equity)

    result_sessions = {}
    for name, metrics in session_metrics.items():
        session_curve = np.asarray(metrics.pop("curve"), dtype=float)
        drawdown = session_curve / np.maximum.accumulate(session_curve) - 1.0
        decisions = metrics["decision_count"]
        bars = metrics["bars"]
        result_sessions[name] = {
            "return": float(metrics.pop("return_factor") - 1.0),
            "max_drawdown": float(drawdown.min()),
            "bars": bars,
            "bar_coverage": float(bars / max(1, end - start)),
            "exposure_bars": metrics["exposure_bars"],
            "exposure_coverage": float(metrics["exposure_bars"] / max(1, bars)),
            "decision_count": decisions,
            "active_signal_decisions": metrics["active_signal_decisions"],
            "active_signal_coverage": float(metrics["active_signal_decisions"] / max(1, decisions)),
            "positioned_decisions": metrics["positioned_decisions"],
            "positioned_coverage": float(metrics["positioned_decisions"] / max(1, decisions)),
            "turnover": float(metrics["turnover"]),
            "trade_count": int(metrics["trade_count"]),
            "mean_scaling_multiplier": float(metrics["scale_sum"] / max(1, decisions)),
        }
    curve_array = np.asarray(curve, dtype=float)
    drawdown = curve_array / np.maximum.accumulate(curve_array) - 1.0
    return {
        "initial_equity": INITIAL_EQUITY,
        "final_equity": float(equity),
        "return": float(equity / INITIAL_EQUITY - 1.0),
        "max_drawdown": float(drawdown.min()),
        "total_turnover": turnover_total,
        "trade_count": trade_count,
        "estimated_cost_paid_dollars": float(cost_paid),
        "gross_exposure_cap": MAX_GROSS_EXPOSURE,
        "asset_exposure_cap": MAX_ASSET_EXPOSURE,
        "sessions": result_sessions,
    }


def calibration_for_fold(observations: list[dict], start: int, end: int, estimates: dict) -> dict:
    rows = {}
    squared_errors = []
    absolute_errors = []
    interval_hits = []
    for session in SESSIONS:
        values = [
            item["net_unit_return"]
            for item in observations
            if item["session"] == session
            and item["decision_row"] >= start - 1
            and item["matures_row"] <= end
        ]
        actual = sample_stats(values)
        prediction = estimates["sessions"][session]
        error = None if actual["mean"] is None else float(actual["mean"] - prediction["shrunk_ev"])
        if error is not None:
            squared_errors.append(error * error)
            absolute_errors.append(abs(error))
            interval_hits.append(
                abs(error)
                <= RISK_OFF_Z
                * math.sqrt(
                    prediction["shrunk_standard_error"] ** 2
                    + (actual["standard_error"] or 0.0) ** 2
                )
            )
        rows[session] = {
            "predicted_shrunk_ev": prediction["shrunk_ev"],
            "predicted_standard_error": prediction["shrunk_standard_error"],
            "training_sample_count": prediction["session_sample_count"],
            "scored_sample_count": actual["sample_count"],
            "realized_mean_net_unit_return": actual["mean"],
            "realized_standard_error": actual["standard_error"],
            "calibration_error_realized_minus_predicted": error,
        }
    return {
        "sessions": rows,
        "mean_absolute_session_ev_error": float(np.mean(absolute_errors)) if absolute_errors else None,
        "root_mean_squared_session_ev_error": float(math.sqrt(np.mean(squared_errors))) if squared_errors else None,
        "combined_80pct_interval_coverage": float(np.mean(interval_hits)) if interval_hits else None,
    }


def run_study() -> dict:
    timestamps, price, volume, flow, profile_ok = load_market()
    selected = fixed_signal(price, flow, profile_ok)
    warmup = max(MOMENTUM_HORIZONS)
    decision_rows = np.arange(warmup, len(timestamps) - 1, REBALANCE_BARS, dtype=np.int64)
    observations = opportunity_rows(timestamps, price, selected, decision_rows)
    calibration_decisions = max(1, len(decision_rows) // 4)
    boundaries = np.linspace(calibration_decisions, len(decision_rows), 4, dtype=int)
    folds = []
    for fold_index in range(3):
        first_decision_index = int(boundaries[fold_index])
        next_decision_index = int(boundaries[fold_index + 1])
        start = int(decision_rows[first_decision_index] + 1)
        end = int(decision_rows[next_decision_index] + 1) if next_decision_index < len(decision_rows) else len(timestamps) - 1
        estimates = frozen_estimates(observations, start)
        folds.append(
            {
                "fold": fold_index + 1,
                "start_index": start,
                "end_index": end,
                "start_ts": int(timestamps[start]),
                "end_ts": int(timestamps[end]),
                "start": iso(int(timestamps[start])),
                "end": iso(int(timestamps[end])),
                "training_cutoff": "strictly matured before fold start; estimates frozen for the scored fold",
                "ev_estimates": estimates,
                "calibration": calibration_for_fold(observations, start, end, estimates),
            }
        )

    variant_results = []
    for variant in VARIANTS:
        fold_results = []
        for fold in folds:
            result = simulate_fold(
                timestamps,
                price,
                selected,
                decision_rows,
                fold["start_index"],
                fold["end_index"],
                variant,
                fold["ev_estimates"],
            )
            result.update({"fold": fold["fold"], "start": fold["start"], "end": fold["end"]})
            fold_results.append(result)
        returns = [item["return"] for item in fold_results]
        drawdowns = [item["max_drawdown"] for item in fold_results]
        accepted = all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20
        variant_results.append(
            {
                "variant": variant,
                "folds": fold_results,
                "mean_fold_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "total_turnover": float(sum(item["total_turnover"] for item in fold_results)),
                "accept": bool(accepted),
            }
        )

    accepted = [item["variant"] for item in variant_results if item["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted) + " passed all three net-of-cost folds and the -20% drawdown limit."
        if accepted
        else "REJECT: no variant was positive after costs in every fold while keeping worst-fold drawdown at or above -20%."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "bar_count": len(timestamps),
            "start_ts": int(timestamps[0]),
            "end_ts": int(timestamps[-1]),
            "start": iso(int(timestamps[0])),
            "end": iso(int(timestamps[-1])),
            "active_signal_opportunities": len(observations),
        },
        "protocol": {
            "source": "Local Kraken raw trades for BTC, ETH, SOL, and HYPE.",
            "five_minute_prices": "Trade-volume VWAP in completed 300-second intervals on the intersection of all four assets.",
            "sessions_utc": {
                "asia": "00:00 inclusive to 08:00 exclusive",
                "europe": "08:00 inclusive to 13:00 exclusive",
                "us": "13:00 inclusive to 21:00 exclusive",
                "overnight": "21:00 inclusive to 24:00 exclusive",
            },
            "fixed_profile_momentum_signal": {
                "tick_bar_size_trades": TICK_BAR_TRADES,
                "profile_lookback_completed_tick_bars": PROFILE_BARS,
                "profile_bin_size": "0.25 times the mean high-low range of the same prior 48 completed tick bars, floored at 1e-6 of decision price",
                "profile_nodes": "top three local HVNs plus local/inter-HVN LVNs",
                "profile_proximity_bps": PROFILE_BAND_BPS,
                "trend_gate": "All 12-, 48-, and 144-bar log returns positive; prior/current completed 12-bar signed aggressor-flow mean nonnegative.",
                "ranking": "Among eligible assets, maximize sum(log momentum_h / sqrt(h)); otherwise cash.",
                "direction": "Long-only; session multipliers are nonnegative and can never reverse the signal.",
            },
            "decision_and_execution": "Signal at a completed five-minute bar, next-bar VWAP execution, hourly decisions, then subsequent-bar returns only.",
            "session_ev_target": "Selected asset's next 12-bar VWAP return less a standardized 20 bps round trip; inactive signals are not EV samples.",
            "causal_estimation": "For each fold, global/session samples must mature by fold start. Estimates are frozen for that fold; no observation from the scored fold selects or updates a session estimate.",
            "shrinkage": {
                "prior_samples_toward_global": SHRINKAGE_PRIOR_SAMPLES,
                "scale": "0.25 + 0.75*NormalCDF(shrunk_EV/SE), clipped to [0.25,1.0]",
                "risk_off": "Cash when the fixed one-sided 80% lower confidence bound is <= 0; otherwise use shrinkage scale.",
            },
            "variants": list(VARIANTS),
            "initial_equity_dollars": INITIAL_EQUITY,
            "max_gross_exposure": MAX_GROSS_EXPOSURE,
            "max_single_asset_exposure": MAX_ASSET_EXPOSURE,
            "cost_bps_per_unit_one_way_turnover": COST_BPS_PER_UNIT_TURNOVER,
            "folds": "First quarter of decision opportunities is pre-fold calibration; the remaining decisions form three contiguous chronological scored folds, each starting from cash and paying final liquidation.",
            "acceptance_rule": "Every one of three folds must be positive after costs and worst-fold drawdown must be no deeper than -20%.",
            "session_attribution": "Session returns and drawdowns compound only event factors attributed to that UTC session; execution costs use decision/execution session and bar PnL uses bar session.",
        },
        "folds": folds,
        "results": variant_results,
        "conclusion": conclusion,
    }


def percent(value) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def render_report(output: dict) -> str:
    lines = [
        "# Causal Session EV Study",
        "",
        "## Conclusion",
        "",
        output["conclusion"],
        "",
        "## Protocol",
        "",
        f"- Data: {', '.join(output['data']['assets'])} local Kraken raw trades; {output['data']['bar_count']:,} common five-minute VWAP bars from {output['data']['start']} to {output['data']['end']}.",
        "- Fixed UTC sessions: Asia 00:00–08:00, Europe 08:00–13:00, US 13:00–21:00, overnight 21:00–24:00 (left-inclusive, right-exclusive).",
        "- Fixed signal: long only near an HVN/LVN from the prior 48 completed 300-trade bars; 12/48/144-bar momentum must all be positive and 12-bar signed flow nonnegative. The highest fixed momentum score is held, or cash.",
        "- Causality: a completed-bar signal executes at the next five-minute VWAP. Session EV samples are next-12-bar returns less 20 bps standardized round-trip cost, and must mature before fold start. Estimates are frozen throughout the scored fold.",
        "- Shrinkage: session mean is shrunk toward prior global EV with 40 prior samples. Scaling is nonnegative and capped at 1; risk-off goes to cash when the one-sided 80% lower bound is not positive. Sessions never reverse the fixed signal.",
        "- Portfolio: $100 starting equity per fold; maximum gross and single-asset exposure 0.75; 10 bps per unit one-way turnover; final liquidation charged.",
        "- Evaluation: first quarter reserved for causal history, then three contiguous chronological folds. Acceptance requires every fold positive after costs and worst-fold drawdown no worse than -20%.",
        "",
        "## Variant Results",
        "",
        "| Variant | Fold 1 | Fold 2 | Fold 3 | Mean fold | Positive | Worst drawdown | Turnover | Accept |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in output["results"]:
        folds = row["folds"]
        lines.append(
            f"| {row['variant']} | {percent(folds[0]['return'])} | {percent(folds[1]['return'])} | {percent(folds[2]['return'])} | "
            f"{percent(row['mean_fold_return'])} | {row['positive_folds']}/3 | {percent(row['worst_fold_drawdown'])} | {row['total_turnover']:.2f} | {'ACCEPT' if row['accept'] else 'REJECT'} |"
        )

    lines += [
        "",
        "## Prior Session EV and Calibration",
        "",
        "All sample counts below are active fixed-signal opportunities, not five-minute bars. `EV ± SE` is the frozen shrunk estimate, while `risk σ` is the shrunk opportunity-return standard deviation; realized EV is scored only on opportunities fully maturing inside the fold.",
        "",
        "| Fold | Session | Prior n | Global n | EV ± SE | Risk σ | 80% lower | Scale | Risk-off | Scored n | Realized EV | Error |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for fold in output["folds"]:
        for session in SESSIONS:
            estimate = fold["ev_estimates"]["sessions"][session]
            calibration = fold["calibration"]["sessions"][session]
            lines.append(
                f"| {fold['fold']} | {session} | {estimate['session_sample_count']} | {estimate['global_sample_count']} | "
                f"{percent(estimate['shrunk_ev'])} ± {percent(estimate['shrunk_standard_error'])} | {percent(estimate['shrunk_return_standard_deviation'])} | "
                f"{percent(estimate['lower_80pct_bound'])} | {estimate['scaling_multiplier']:.3f} | {'yes' if estimate['risk_off'] else 'no'} | "
                f"{calibration['scored_sample_count']} | {percent(calibration['realized_mean_net_unit_return'])} | "
                f"{percent(calibration['calibration_error_realized_minus_predicted'])} |"
            )
        cal = fold["calibration"]
        lines.append(
            f"| {fold['fold']} | **calibration summary** |  |  | MAE {percent(cal['mean_absolute_session_ev_error'])} |  | "
            f"RMSE {percent(cal['root_mean_squared_session_ev_error'])} |  | 80% coverage {percent(cal['combined_80pct_interval_coverage'])} |  |  |  |"
        )

    lines += [
        "",
        "## Per-Session Strategy Coverage and Risk",
        "",
        "Returns/drawdowns are session-attributed compound event returns. Coverage reports signal decisions, deployed decisions, and exposed bars; turnover and trade events include changes executed in that session.",
        "",
        "| Variant | Fold | Session | Bars | Signal/decisions | Deployed/decisions | Exposed bars | Return | Drawdown | Turnover | Trades |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in output["results"]:
        for fold in variant["folds"]:
            for session in SESSIONS:
                row = fold["sessions"][session]
                lines.append(
                    f"| {variant['variant']} | {fold['fold']} | {session} | {row['bars']} ({row['bar_coverage']:.1%}) | "
                    f"{row['active_signal_decisions']}/{row['decision_count']} ({row['active_signal_coverage']:.1%}) | "
                    f"{row['positioned_decisions']}/{row['decision_count']} ({row['positioned_coverage']:.1%}) | "
                    f"{row['exposure_bars']}/{row['bars']} ({row['exposure_coverage']:.1%}) | {percent(row['return'])} | "
                    f"{percent(row['max_drawdown'])} | {row['turnover']:.3f} | {row['trade_count']} |"
                )

    lines += [
        "",
        "## Interpretation",
        "",
        "The baseline isolates the fixed profile-momentum signal. Shrinkage may change only its long exposure, while risk-off may replace it with cash; neither can take the opposite side. The decision is therefore based on out-of-sample fold stability after explicit turnover costs, not on whichever UTC session happened to look best inside a scored fold.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    output = run_study()
    (HERE / "session_ev_study.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    (HERE / "SESSION_EV_STUDY.md").write_text(render_report(output))
    summary = {
        "conclusion": output["conclusion"],
        "results": [
            {
                "variant": row["variant"],
                "fold_returns": [fold["return"] for fold in row["folds"]],
                "worst_fold_drawdown": row["worst_fold_drawdown"],
                "accept": row["accept"],
            }
            for row in output["results"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
