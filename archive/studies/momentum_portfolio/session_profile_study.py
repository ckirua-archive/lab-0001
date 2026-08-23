#!/usr/bin/env python3
"""Fixed UTC-session study for a causal HMA/EWMA trend plus 300-tick profiles."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stink-quoter"))

from stink_quoter.data.kraken import load_trades  # noqa: E402
from stink_quoter.strategy.bars import build_tick_bars  # noqa: E402
from stink_quoter.strategy.profile import build_volume_profile  # noqa: E402

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
BAR_SECONDS = 300
TICK_TRADES = 300
PROFILE_LOOKBACK = 48
PROFILE_ATR_MULT = 0.25
PROFILE_BAND_BPS = 30.0
TOP_HVN = 3
HMA_FAST = 24
HMA_SLOW = 96
HMA_SLOPE_LAG = 24
EWMA_SPANS = (12, 48, 144)
EWMA_SLOPE_LAGS = (6, 24, 72)
FLOW_WINDOW = 12
REBALANCE_BARS = 12
COST_BPS_PER_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_TURNOVER / 10_000.0
SESSIONS = (
    ("asia", 0, 8),
    ("europe", 8, 13),
    ("us", 13, 21),
    ("overnight", 21, 24),
)
VARIANTS = (
    ("all_sessions", frozenset(name for name, _, _ in SESSIONS)),
    ("asia_only", frozenset(("asia",))),
    ("europe_only", frozenset(("europe",))),
    ("us_only", frozenset(("us",))),
    ("overnight_only", frozenset(("overnight",))),
)


def iso_timestamp(timestamp: int | float) -> str:
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def session_name(timestamp: int | float) -> str:
    hour = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).hour
    for name, start, end in SESSIONS:
        if start <= hour < end:
            return name
    raise AssertionError(f"uncovered UTC hour {hour}")


def five_minute_bars(trades) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate local raw trades into five-minute raw-VWAP observations."""
    bucket = (np.asarray(trades.ts, dtype=np.int64) // BAR_SECONDS) * BAR_SECONDS
    timestamp, first = np.unique(bucket, return_index=True)
    volume = np.add.reduceat(np.asarray(trades.volume, dtype=float), first)
    price_volume = np.add.reduceat(
        np.asarray(trades.price, dtype=float) * np.asarray(trades.volume, dtype=float), first
    )
    signed_volume = np.add.reduceat(
        np.asarray(trades.volume, dtype=float)
        * np.where(np.asarray(trades.side) == "b", 1.0, -1.0),
        first,
    )
    return timestamp, price_volume / volume, volume, signed_volume / volume


def profile_locations(trades, timestamps: np.ndarray, price: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Map profiles from prior completed 300-trade bars to each completed 5m bar."""
    info = build_tick_bars(trades, TICK_TRADES)
    near_hvn = np.zeros(len(timestamps), dtype=bool)
    near_lvn = np.zeros(len(timestamps), dtype=bool)
    available = np.zeros(len(timestamps), dtype=bool)
    completed = np.searchsorted(info.end_ts, timestamps + BAR_SECONDS, side="right")
    band = PROFILE_BAND_BPS * 1e-4
    for row, end in enumerate(completed):
        end = int(end)
        if end < PROFILE_LOOKBACK:
            continue
        start = end - PROFILE_LOOKBACK
        ranges = info.high[start:end] - info.low[start:end]
        bin_size = float(np.mean(ranges) * PROFILE_ATR_MULT)
        if not np.isfinite(bin_size) or bin_size <= 0.0:
            continue
        profile = build_volume_profile(
            info.typical[start:end],
            info.volume[start:end],
            bin_size=bin_size,
            top_hvn=TOP_HVN,
        )
        available[row] = profile.bin_centers.size > 0
        px = float(price[row])
        if profile.hvn_idx.size:
            nodes = profile.bin_centers[profile.hvn_idx]
            near_hvn[row] = bool(np.any(np.abs(px / nodes - 1.0) <= band))
        if profile.lvn_idx.size:
            nodes = profile.bin_centers[profile.lvn_idx]
            near_lvn[row] = bool(np.any(np.abs(px / nodes - 1.0) <= band))
    return near_hvn, near_lvn, available, len(info)


def load_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load each tape once, derive raw bars and causal profile locations, then align."""
    per_asset = []
    info_counts = {}
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        timestamp, price, volume, flow = five_minute_bars(trades)
        near_hvn, near_lvn, available, count = profile_locations(trades, timestamp, price)
        info_counts[asset] = int(count)
        per_asset.append((timestamp, price, volume, flow, near_hvn, near_lvn, available))

    common = per_asset[0][0]
    for rows in per_asset[1:]:
        common = np.intersect1d(common, rows[0])

    price_columns = []
    volume_columns = []
    flow_columns = []
    hvn_columns = []
    lvn_columns = []
    available_columns = []
    for timestamp, price, volume, flow, hvn, lvn, available in per_asset:
        index = np.searchsorted(timestamp, common)
        price_columns.append(price[index])
        volume_columns.append(volume[index])
        flow_columns.append(flow[index])
        hvn_columns.append(hvn[index])
        lvn_columns.append(lvn[index])
        available_columns.append(available[index])
    return (
        common,
        np.column_stack(price_columns),
        np.column_stack(volume_columns),
        np.column_stack(flow_columns),
        np.column_stack(hvn_columns),
        np.column_stack(lvn_columns),
        np.column_stack(available_columns),
        info_counts,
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
        first_valid = np.flatnonzero(np.isfinite(composite[:, asset]))
        if first_valid.size:
            first = int(first_valid[0])
            filtered = np.convolve(
                composite[first:, asset], weights[::-1] / weights.sum(), mode="valid"
            )
            result[first + root - 1 :, asset] = filtered
    return result


def ewma(values: np.ndarray, span: int) -> np.ndarray:
    result = np.empty_like(values, dtype=float)
    result[0] = values[0]
    alpha = 2.0 / (span + 1.0)
    for row in range(1, len(values)):
        result[row] = alpha * values[row] + (1.0 - alpha) * result[row - 1]
    return result


def preceding_mean(values: np.ndarray, window: int) -> np.ndarray:
    total = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window:] = (total[window:-1] - total[:-window - 1]) / window
    return result


def make_signals(price: np.ndarray, flow: np.ndarray, near_hvn: np.ndarray, near_lvn: np.ndarray) -> dict:
    """Build one predeclared trend signal and its fixed profile interactions."""
    log_price = np.log(price)
    hma_fast = hull_moving_average(log_price, HMA_FAST)
    hma_slow = hull_moving_average(log_price, HMA_SLOW)
    hma_positive = (
        (log_price > hma_fast)
        & (hma_fast > hma_slow)
        & (hma_fast > np.roll(hma_fast, HMA_SLOPE_LAG, axis=0))
        & (hma_slow > np.roll(hma_slow, HMA_SLOPE_LAG, axis=0))
    )
    hma_positive[:HMA_SLOPE_LAG] = False

    averages = [ewma(price, span) for span in EWMA_SPANS]
    ewma_positive = (averages[0] > averages[1]) & (averages[1] > averages[2])
    for average, lag in zip(averages, EWMA_SLOPE_LAGS):
        positive_slope = np.zeros_like(price, dtype=bool)
        positive_slope[lag:] = average[lag:] > average[:-lag]
        ewma_positive &= positive_slope

    prior_flow = preceding_mean(flow, FLOW_WINDOW)
    core = hma_positive & ewma_positive & (prior_flow >= 0.0)
    return {
        "core_trend": core,
        "near_hvn": core & near_hvn,
        "near_lvn": core & near_lvn,
        "profile_either": core & (near_hvn | near_lvn),
    }


def max_drawdown(curve: list[float]) -> float:
    values = np.asarray(curve, dtype=float)
    peak = np.maximum.accumulate(values)
    return float(np.min(values / peak - 1.0))

def decision_indices(timestamps: np.ndarray, start: int, end: int) -> np.ndarray:
    """Hourly UTC decision closes inside a fold, excluding its unusable last bar."""
    rows = np.arange(start, end - 1, dtype=int)
    closes = timestamps[rows] + BAR_SECONDS
    return rows[closes % (REBALANCE_BARS * BAR_SECONDS) == 0]




def simulate_fold(
    price: np.ndarray,
    signal: np.ndarray,
    timestamps: np.ndarray,
    start: int,
    end: int,
    allowed_sessions: frozenset[str],
) -> dict:
    """Run one fold from cash; decisions execute one raw-VWAP bar later."""
    n_assets = price.shape[1]
    targets = {}
    for decision in decision_indices(timestamps, start, end):
        execution = decision + 1
        session = session_name(int(timestamps[decision] + BAR_SECONDS))
        desired = np.zeros(n_assets, dtype=float)
        if session in allowed_sessions:
            eligible = signal[decision]
            if np.any(eligible):
                desired[eligible] = 1.0 / int(np.sum(eligible))
        targets[execution] = (desired, session, decision)

    weights = np.zeros(n_assets, dtype=float)
    equity = 1.0
    curve = [equity]
    turnover = 0.0
    entry_asset_events = 0
    observations = []
    active = None

    for row in range(start, end - 1):
        if row in targets:
            if active is not None:
                active["net_return"] = float(equity / active.pop("start_equity") - 1.0)
                observations.append(active)
            desired, session, decision = targets[row]
            trade_turnover = float(np.abs(desired - weights).sum())
            entry_asset_events += int(np.sum((desired > 0.0) & (weights <= 0.0)))
            active = {
                "session": session,
                "decision_index": int(decision),
                "invested": bool(np.sum(desired) > 0.0),
                "assets_held": int(np.sum(desired > 0.0)),
                "turnover": trade_turnover,
                "start_equity": equity,
            }
            if trade_turnover > 0.0:
                equity *= 1.0 - COST_RATE * trade_turnover
                turnover += trade_turnover
            weights = desired
            curve.append(equity)

        bar_return = price[row + 1] / price[row] - 1.0
        equity *= 1.0 + float(np.dot(weights, bar_return))
        curve.append(equity)

    closing_turnover = float(np.abs(weights).sum())
    if closing_turnover > 0.0:
        equity *= 1.0 - COST_RATE * closing_turnover
        turnover += closing_turnover
        curve.append(equity)
    if active is not None:
        active["net_return"] = float(equity / active.pop("start_equity") - 1.0)
        observations.append(active)

    invested = [row for row in observations if row["invested"]]
    return {
        "return": float(equity - 1.0),
        "max_drawdown": max_drawdown(curve),
        "turnover": float(turnover),
        "turnover_cost_estimate": float(turnover * COST_RATE),
        "entry_asset_events": int(entry_asset_events),
        "invested_intervals": len(invested),
        "decision_intervals": len(observations),
        "invested_interval_returns": [float(row["net_return"]) for row in invested],
    }


def ev_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {
            "observations": 0,
            "mean_net_interval_return_bps": None,
            "standard_error_bps": None,
            "positive_rate": None,
        }
    standard_error = float(np.std(array, ddof=1) / np.sqrt(array.size)) if array.size > 1 else None
    return {
        "observations": int(array.size),
        "mean_net_interval_return_bps": float(np.mean(array) * 10_000.0),
        "standard_error_bps": None if standard_error is None else standard_error * 10_000.0,
        "positive_rate": float(np.mean(array > 0.0)),
    }


def aggregate_folds(folds: list[dict]) -> dict:
    returns = [row["return"] for row in folds]
    interval_returns = [value for row in folds for value in row["invested_interval_returns"]]
    public_folds = []
    for number, row in enumerate(folds, 1):
        public_folds.append({key: value for key, value in row.items() if key != "invested_interval_returns"} | {"fold": number})
    worst_drawdown = min(row["max_drawdown"] for row in folds)
    return {
        "folds": public_folds,
        "compound_return": float(np.prod(np.asarray(returns) + 1.0) - 1.0),
        "mean_fold_return": float(np.mean(returns)),
        "positive_folds": int(np.sum(np.asarray(returns) > 0.0)),
        "worst_fold_drawdown": float(worst_drawdown),
        "turnover": float(sum(row["turnover"] for row in folds)),
        "entry_asset_events": int(sum(row["entry_asset_events"] for row in folds)),
        "invested_intervals": int(sum(row["invested_intervals"] for row in folds)),
        "estimated_ev": ev_summary(interval_returns),
        "accepted": bool(all(value > 0.0 for value in returns) and worst_drawdown >= -0.20),
    }


def evaluate(
    price: np.ndarray,
    signal: np.ndarray,
    timestamps: np.ndarray,
    fold_bounds: list[tuple[int, int]],
    allowed: frozenset[str],
) -> dict:
    return aggregate_folds(
        [simulate_fold(price, signal, timestamps, start, end, allowed) for start, end in fold_bounds]
    )


def coverage_by_session(
    timestamps: np.ndarray,
    signals: dict,
    near_hvn: np.ndarray,
    near_lvn: np.ndarray,
    fold_bounds: list[tuple[int, int]],
) -> dict:
    output = {}
    decision_rows = np.concatenate(
        [decision_indices(timestamps, start, end) for start, end in fold_bounds]
    )
    decision_sessions = np.asarray(
        [session_name(int(timestamps[row] + BAR_SECONDS)) for row in decision_rows], dtype=object
    )
    for name, _, _ in SESSIONS:
        rows = decision_rows[decision_sessions == name]
        denominator = int(len(rows) * len(ASSETS))
        hvn_count = int(np.sum(near_hvn[rows]))
        lvn_count = int(np.sum(near_lvn[rows]))
        either_count = int(np.sum(near_hvn[rows] | near_lvn[rows]))
        overlap_count = int(np.sum(near_hvn[rows] & near_lvn[rows]))
        core_count = int(np.sum(signals["core_trend"][rows]))
        either_signal = int(np.sum(signals["profile_either"][rows]))
        output[name] = {
            "decision_points": int(len(rows)),
            "asset_observations": denominator,
            "near_hvn_observations": hvn_count,
            "near_lvn_observations": lvn_count,
            "near_either_observations": either_count,
            "hvn_lvn_overlap_observations": overlap_count,
            "near_hvn_rate": float(hvn_count / denominator) if denominator else None,
            "near_lvn_rate": float(lvn_count / denominator) if denominator else None,
            "near_either_rate": float(either_count / denominator) if denominator else None,
            "core_trend_signals": core_count,
            "profile_conditioned_signals": either_signal,
            "profile_coverage_given_core_trend": float(either_signal / core_count) if core_count else None,
        }
    return output


def format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:+.2f}%"


def format_bps(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def build_study() -> dict:
    timestamps, price, volume, flow, near_hvn, near_lvn, available, info_counts = load_inputs()
    signals = make_signals(price, flow, near_hvn, near_lvn)

    finite_signal_start = max(
        HMA_SLOW + int(np.sqrt(HMA_SLOW)) - 2 + HMA_SLOPE_LAG,
        EWMA_SPANS[-1] + EWMA_SLOPE_LAGS[-1],
        FLOW_WINDOW,
    )
    profile_ready = np.flatnonzero(np.all(available, axis=1))
    if not profile_ready.size:
        raise RuntimeError("no common bar has a completed profile for all assets")
    valid_start = max(finite_signal_start, int(profile_ready[0]))
    usable = len(timestamps) - valid_start
    boundaries = [valid_start + usable * fold // 3 for fold in range(4)]
    boundaries[-1] = len(timestamps)
    fold_bounds = list(zip(boundaries[:-1], boundaries[1:]))
    if any(end - start < REBALANCE_BARS + 2 for start, end in fold_bounds):
        raise RuntimeError("insufficient data for three chronological folds")

    combined_variants = {
        name: evaluate(price, signals["profile_either"], timestamps, fold_bounds, allowed)
        for name, allowed in VARIANTS
    }
    interactions = {}
    for name, _, _ in SESSIONS:
        allowed = frozenset((name,))
        interactions[name] = {
            signal_name: evaluate(price, signal, timestamps, fold_bounds, allowed)
            for signal_name, signal in signals.items()
        }

    coverage = coverage_by_session(timestamps, signals, near_hvn, near_lvn, fold_bounds)
    accepted = [name for name, result in combined_variants.items() if result["accepted"]]
    accepted_interactions = [
        f"{session}/{signal_name}"
        for session, rows in interactions.items()
        for signal_name, result in rows.items()
        if result["accepted"]
    ]
    accepted_profile_interactions = [
        name for name in accepted_interactions if not name.endswith("/core_trend")
    ]
    session_returns = {
        name: interactions[name]["profile_either"]["compound_return"] for name, _, _ in SESSIONS
    }
    best_session = max(session_returns, key=session_returns.get)
    worst_session = min(session_returns, key=session_returns.get)
    hvn_ev = {
        name: interactions[name]["near_hvn"]["estimated_ev"]["mean_net_interval_return_bps"]
        for name, _, _ in SESSIONS
    }
    lvn_ev = {
        name: interactions[name]["near_lvn"]["estimated_ev"]["mean_net_interval_return_bps"]
        for name, _, _ in SESSIONS
    }

    fold_rows = []
    for number, (start, end) in enumerate(fold_bounds, 1):
        fold_rows.append(
            {
                "fold": number,
                "start_index": int(start),
                "end_index_exclusive": int(end),
                "decision_start_bar": iso_timestamp(int(timestamps[start])),
                "decision_start_close": iso_timestamp(int(timestamps[start] + BAR_SECONDS)),
                "last_bar_start": iso_timestamp(int(timestamps[end - 1])),
                "last_bar_close": iso_timestamp(int(timestamps[end - 1] + BAR_SECONDS)),
            }
        )

    study = {
        "data": {
            "assets": list(ASSETS),
            "bars": int(len(timestamps)),
            "evaluated_bars": int(len(timestamps) - valid_start),
            "raw_bar_start": iso_timestamp(int(timestamps[0])),
            "raw_bar_end_close": iso_timestamp(int(timestamps[-1] + BAR_SECONDS)),
            "evaluation_start_close": iso_timestamp(int(timestamps[valid_start] + BAR_SECONDS)),
            "completed_300_tick_bars": info_counts,
        },
        "protocol": {
            "source": "Local Kraken raw trades for BTC, ETH, SOL, and HYPE; common five-minute buckets use raw-trade VWAP, volume, and aggressor-signed volume.",
            "bar_clock": "A timestamp labels the UTC start of [t,t+5m); every decision is made at t+5m after that bucket is complete.",
            "sessions_utc": {
                name: {"start_hour_inclusive": start, "end_hour_exclusive": end}
                for name, start, end in SESSIONS
            },
            "session_assignment": "A decision belongs to the fixed UTC session containing its completed five-minute decision time. Boundaries were fixed before evaluation.",
            "trend_signal": "Long permission requires log VWAP > HMA(24) > HMA(96), both HMAs above their values 24 bars earlier, EWMA(12) > EWMA(48) > EWMA(144), each EWMA above its value 6/24/72 bars earlier respectively, and mean signed-volume imbalance over the 12 completed bars preceding the decision >= 0.",
            "profile_signal": "For each asset, group consecutive raw prints into non-overlapping 300-trade bars and drop the incomplete tail. At each completed five-minute decision use only 300-trade bars whose final print timestamp is <= decision time. The preceding 48 complete tick bars form a typical-price-by-volume histogram with bin width 0.25 times their mean high-low range. The strongest three local volume maxima are HVNs; local minima plus the thinnest bins between HVNs are LVNs. Profile permission is within 30 bps of any HVN or LVN.",
            "profile_interactions": "The core trend, core+HVN, core+LVN, and core+(HVN or LVN) definitions are identical in every session. Session is only a permission mask.",
            "portfolio": "Long-only, equal weight across eligible assets, unit maximum gross exposure; otherwise cash. Decisions occur at completed UTC hours, so the fixed session boundaries are always decision points.",
            "execution": "A decision on completed bar t executes at raw-trade VWAP of t+1. Positions earn only later bar-to-bar returns. Each fold starts from cash and any terminal holding is force-closed.",
            "cost_bps_per_unit_one_way_turnover": COST_BPS_PER_TURNOVER,
            "folds": 3,
            "selection": "All signal thresholds, UTC boundaries, and all/one-session permission variants were predeclared. No fold estimates parameters or selects sessions for the fold it scores.",
            "acceptance_rule": "Accept only if all three fold net returns are strictly positive after costs and worst fold drawdown is no deeper than -20%.",
            "ev_definition": "Mean net return of invested nominal 60-minute decision intervals, including turnover charged when the interval target is established and terminal closing cost in the last, potentially shorter interval; standard error is the sample standard deviation divided by sqrt(n). Intervals are descriptive and serially dependent.",
        },
        "folds": fold_rows,
        "session_coverage": coverage,
        "fixed_profile_session_variants": combined_variants,
        "profile_interactions_by_session": interactions,
        "conclusion": {
            "accepted_profile_permission_variants": accepted,
            "any_fold_stable_profile_permission_variant": bool(accepted),
            "accepted_session_interactions_including_ungated_core": accepted_interactions,
            "accepted_profile_interactions": accepted_profile_interactions,
            "best_profile_session_by_compound_return": best_session,
            "best_profile_session_compound_return": session_returns[best_session],
            "worst_profile_session_by_compound_return": worst_session,
            "worst_profile_session_compound_return": session_returns[worst_session],
            "hvn_mean_interval_ev_bps_by_session": hvn_ev,
            "lvn_mean_interval_ev_bps_by_session": lvn_ev,
            "profile_interactions_differ_descriptively": bool(
                len({round(value, 8) for value in session_returns.values()}) > 1
            ),
            "decision": "ACCEPT" if accepted else "REJECT",
            "interpretation": "Session differences are descriptive conditioning results, not session selection. A fixed variant is credible under the stated screen only when every fold is positive and worst fold drawdown is at least -20%.",
        },
    }
    return study


def markdown_report(study: dict) -> str:
    protocol = study["protocol"]
    conclusion = study["conclusion"]
    lines = [
        "# Fixed UTC Session × 300-Tick Profile Trend Study",
        "",
        f"**Profile-conditioned decision: {conclusion['decision']}.** "
        + (
            "Fold-stable fixed profile-permission variants: "
            + ", ".join(conclusion["accepted_profile_permission_variants"])
            + "."
            if conclusion["accepted_profile_permission_variants"]
            else "No fixed profile-conditioned session-permission variant passed the predeclared fold-stability screen."
        ),
        "",
        "## Exact fixed protocol",
        "",
        "| UTC session | Inclusive start | Exclusive end |",
        "|---|---:|---:|",
    ]
    for name, bounds in protocol["sessions_utc"].items():
        lines.append(f"| {name.title()} | {bounds['start_hour_inclusive']:02d}:00 | {bounds['end_hour_exclusive']:02d}:00 |")
    lines += [
        "",
        protocol["session_assignment"],
        "",
        f"**Signal:** {protocol['trend_signal']}",
        "",
        f"**Profile:** {protocol['profile_signal']}",
        "",
        f"**Portfolio/execution:** {protocol['portfolio']} {protocol['execution']} Cost is {protocol['cost_bps_per_unit_one_way_turnover']:.1f} bps per unit of one-way turnover.",
        "",
        f"**Evaluation:** {protocol['selection']} {protocol['acceptance_rule']}",
        "",
        "## Fixed profile-conditioned session variants",
        "",
        "| Variant | Fold returns | Compound | Worst fold DD | Turnover | Entry legs | EV bps/interval ± SE (n) | Result |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, result in study["fixed_profile_session_variants"].items():
        fold_text = ", ".join(format_percent(row["return"]) for row in result["folds"])
        ev = result["estimated_ev"]
        ev_text = f"{format_bps(ev['mean_net_interval_return_bps'])} ± {format_bps(ev['standard_error_bps'])} ({ev['observations']})"
        lines.append(
            f"| {name} | {fold_text} | {format_percent(result['compound_return'])} | "
            f"{format_percent(result['worst_fold_drawdown'])} | {result['turnover']:.2f} | "
            f"{result['entry_asset_events']} | {ev_text} | {'ACCEPT' if result['accepted'] else 'reject'} |"
        )

    lines += [
        "",
        "## Session coverage",
        "",
        "Coverage is measured only at the common hourly decision grid inside the three scored folds. Each asset at each decision is one observation.",
        "",
        "| Session | Decisions | Asset obs. | Near HVN | Near LVN | Either | Core trend | Profile trend | Profile/core |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in study["session_coverage"].items():
        lines.append(
            f"| {name.title()} | {row['decision_points']} | {row['asset_observations']} | "
            f"{row['near_hvn_observations']} ({100 * row['near_hvn_rate']:.1f}%) | "
            f"{row['near_lvn_observations']} ({100 * row['near_lvn_rate']:.1f}%) | "
            f"{row['near_either_observations']} ({100 * row['near_either_rate']:.1f}%) | "
            f"{row['core_trend_signals']} | {row['profile_conditioned_signals']} | "
            f"{100 * row['profile_coverage_given_core_trend']:.1f}% |"
        )

    lines += [
        "",
        "## HVN/LVN interactions by session",
        "",
        "Each cell is a separately run, fixed session-only strategy. `Core` has no profile gate; HVN, LVN, and Either apply the named fixed location gate to the identical trend signal.",
        "",
        "| Session | Interaction | Fold returns | Compound | Worst DD | Turnover | Trades | EV bps ± SE (n) | Stable? |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    labels = {"core_trend": "Core", "near_hvn": "HVN", "near_lvn": "LVN", "profile_either": "Either"}
    for session, interactions in study["profile_interactions_by_session"].items():
        for signal_name, result in interactions.items():
            folds = ", ".join(format_percent(row["return"]) for row in result["folds"])
            ev = result["estimated_ev"]
            lines.append(
                f"| {session.title()} | {labels[signal_name]} | {folds} | {format_percent(result['compound_return'])} | "
                f"{format_percent(result['worst_fold_drawdown'])} | {result['turnover']:.2f} | "
                f"{result['entry_asset_events']} | {format_bps(ev['mean_net_interval_return_bps'])} ± "
                f"{format_bps(ev['standard_error_bps'])} ({ev['observations']}) | {'yes' if result['accepted'] else 'no'} |"
            )

    best = conclusion["best_profile_session_by_compound_return"]
    worst = conclusion["worst_profile_session_by_compound_return"]
    lines += [
        "",
        "## Interpretation",
        "",
        f"The combined profile interaction was strongest descriptively in **{best}** ({format_percent(conclusion['best_profile_session_compound_return'])}) and weakest in **{worst}** ({format_percent(conclusion['worst_profile_session_compound_return'])}). This is a comparison of predeclared conditions, not a rule for selecting a session after seeing a fold.",
        "",
        "HVN mean net interval EV by session: " + "; ".join(
            f"{name} {format_bps(value)} bps" for name, value in conclusion["hvn_mean_interval_ev_bps_by_session"].items()
        ) + ".",
        "",
        "LVN mean net interval EV by session: " + "; ".join(
            f"{name} {format_bps(value)} bps" for name, value in conclusion["lvn_mean_interval_ev_bps_by_session"].items()
        ) + ".",
        "",
        "The uncertainty estimates are descriptive: hourly intervals overlap persistent regimes and are not IID. Sparse profile-conditioned samples should not be interpreted as proof of a session-specific edge.",
        "",
        "## Data and causality audit",
        "",
        f"- Common five-minute bars: {study['data']['bars']:,}; evaluated bars: {study['data']['evaluated_bars']:,}; evaluation begins {study['data']['evaluation_start_close']}.",
        "- Completed 300-trade bars: " + ", ".join(f"{asset} {count:,}" for asset, count in study["data"]["completed_300_tick_bars"].items()) + ".",
        "- A profile includes only tick bars completed by the five-minute decision time; the incomplete tick-bar tail is dropped.",
        "- Trend and flow use completed bars only; the flow window excludes the just-completed decision bar.",
        "- Every fold starts from cash, targets execute one bar later, and terminal inventory is charged to close.",
        "- No session boundary, profile threshold, signal parameter, or permission variant is selected using a scored fold.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    study = build_study()
    (HERE / "session_profile_study.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    (HERE / "SESSION_PROFILE_STUDY.md").write_text(markdown_report(study))
    print(json.dumps({"conclusion": study["conclusion"], "data": study["data"]}, indent=2))


if __name__ == "__main__":
    main()
