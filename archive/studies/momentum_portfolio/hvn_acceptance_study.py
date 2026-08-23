#!/usr/bin/env python3
"""Causal 300-tick HVN acceptance/rejection trend study.

Five-minute raw-trade VWAP bars drive decisions and execution. Completed 300-tick
profiles are mapped strictly to later five-minute decision bars. A decision made
from completed bar t can only change weights at raw VWAP of bar t+1.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stink-quoter"))

from stink_quoter.data.kraken import KrakenData, ObjectStorageAuth  # noqa: E402
from stink_quoter.strategy.bars import build_tick_bars  # noqa: E402
from stink_quoter.strategy.profile import profile_from_info_bars  # noqa: E402

ASSETS = ("BTC", "ETH", "SOL", "HYPE")
FIVE_MINUTE_SECONDS = 300
TICK_BAR_TRADES = 300
PROFILE_LOOKBACK_BARS = 48
PROFILE_TOP_HVN = 3
PROFILE_ATR_MULTIPLIER = 0.25
AREA_HALF_WIDTH_BPS = 10.0
COST_BPS_PER_UNIT_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_UNIT_TURNOVER / 10_000.0
FLOW_WINDOW = 3
FLOW_THRESHOLD = 0.05
VWAP_WINDOW = 12
MOMENTUM_BARS = 12

# Fixed before evaluation. Controls isolate the profile contribution while the
# four study variants use the same matched trend and confirmation definitions.
CONFIGURATIONS = (
    {
        "name": "trend_control_hma2h_ewma8h",
        "kind": "trend_control",
        "hma_bars": 24,
        "ewma_span": 96,
        "slope_lag_bars": 6,
        "require_flow_vwap": False,
        "matched_control": None,
    },
    {
        "name": "hvn_accept_hma2h_ewma8h",
        "kind": "hvn_acceptance",
        "hma_bars": 24,
        "ewma_span": 96,
        "slope_lag_bars": 6,
        "require_flow_vwap": False,
        "matched_control": "trend_control_hma2h_ewma8h",
    },
    {
        "name": "trend_control_hma2h_ewma8h_flow_vwap",
        "kind": "trend_control",
        "hma_bars": 24,
        "ewma_span": 96,
        "slope_lag_bars": 6,
        "require_flow_vwap": True,
        "matched_control": None,
    },
    {
        "name": "hvn_accept_hma2h_ewma8h_flow_vwap",
        "kind": "hvn_acceptance",
        "hma_bars": 24,
        "ewma_span": 96,
        "slope_lag_bars": 6,
        "require_flow_vwap": True,
        "matched_control": "trend_control_hma2h_ewma8h_flow_vwap",
    },
    {
        "name": "trend_control_hma4h_ewma16h",
        "kind": "trend_control",
        "hma_bars": 48,
        "ewma_span": 192,
        "slope_lag_bars": 12,
        "require_flow_vwap": False,
        "matched_control": None,
    },
    {
        "name": "hvn_accept_hma4h_ewma16h",
        "kind": "hvn_acceptance",
        "hma_bars": 48,
        "ewma_span": 192,
        "slope_lag_bars": 12,
        "require_flow_vwap": False,
        "matched_control": "trend_control_hma4h_ewma16h",
    },
    {
        "name": "trend_control_hma4h_ewma16h_flow_vwap",
        "kind": "trend_control",
        "hma_bars": 48,
        "ewma_span": 192,
        "slope_lag_bars": 12,
        "require_flow_vwap": True,
        "matched_control": None,
    },
    {
        "name": "hvn_accept_hma4h_ewma16h_flow_vwap",
        "kind": "hvn_acceptance",
        "hma_bars": 48,
        "ewma_span": 192,
        "slope_lag_bars": 12,
        "require_flow_vwap": True,
        "matched_control": "trend_control_hma4h_ewma16h_flow_vwap",
    },
)


def local_client() -> KrakenData:
    """Create a local-only loader without requiring irrelevant cloud secrets."""
    auth = ObjectStorageAuth(
        url="http://127.0.0.1",
        region="local-only",
        access_key="local-only",
        secret_key="local-only",
    )
    return KrakenData(bucket="local-only", auth=auth)


def aggregate_five_minute(trades) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate raw prints to timestamp, raw VWAP, volume, and signed flow."""
    bucket = (trades.ts // FIVE_MINUTE_SECONDS).astype(np.int64) * FIVE_MINUTE_SECONDS
    timestamp, starts = np.unique(bucket, return_index=True)
    volume = np.add.reduceat(trades.volume, starts)
    notional = np.add.reduceat(trades.price * trades.volume, starts)
    signed_volume = np.add.reduceat(
        trades.volume * np.where(trades.side == "b", 1.0, -1.0), starts
    )
    return timestamp, notional / volume, volume, signed_volume / volume


def load_market() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """Load each asset once, then align raw five-minute bars by intersection."""
    client = local_client()
    trades_by_asset = {
        asset: client.load_trades(asset, source="local", limit=None) for asset in ASSETS
    }
    raw_bars = {asset: aggregate_five_minute(trades_by_asset[asset]) for asset in ASSETS}
    common = raw_bars[ASSETS[0]][0]
    for asset in ASSETS[1:]:
        common = np.intersect1d(common, raw_bars[asset][0])
    price_columns = []
    volume_columns = []
    flow_columns = []
    for asset in ASSETS:
        timestamp, price, volume, flow = raw_bars[asset]
        index = np.searchsorted(timestamp, common)
        price_columns.append(price[index])
        volume_columns.append(volume[index])
        flow_columns.append(flow[index])
    return (
        common,
        np.column_stack(price_columns),
        np.column_stack(volume_columns),
        np.column_stack(flow_columns),
        trades_by_asset,
        raw_bars,
    )


def weighted_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    """Trailing WMA through each completed row."""
    weights = np.arange(1.0, period + 1.0)
    result = np.full_like(values, np.nan, dtype=float)
    for asset in range(values.shape[1]):
        result[period - 1 :, asset] = np.convolve(
            values[:, asset], weights[::-1] / weights.sum(), mode="valid"
        )
    return result


def hull_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    """Standard causal HMA: WMA(sqrt(n)) of 2 WMA(n/2) minus WMA(n)."""
    half = weighted_moving_average(values, period // 2)
    full = weighted_moving_average(values, period)
    composite = 2.0 * half - full
    root = int(np.sqrt(period))
    result = np.full_like(values, np.nan, dtype=float)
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
    """Recursive EWMA; row t contains no observation after t."""
    alpha = 2.0 / (span + 1.0)
    result = np.empty_like(values, dtype=float)
    result[0] = values[0]
    for row in range(1, len(values)):
        result[row] = alpha * values[row] + (1.0 - alpha) * result[row - 1]
    return result


def trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing arithmetic mean ending at each completed row."""
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    result = np.full_like(values, np.nan, dtype=float)
    result[window - 1 :] = (cumulative[window:] - cumulative[:-window]) / window
    return result


def preceding_vwap(price: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
    """VWAP of rows [t-window, t), excluding the completed decision row."""
    numerator = np.vstack((np.zeros((1, price.shape[1])), np.cumsum(price * volume, axis=0)))
    denominator = np.vstack((np.zeros((1, price.shape[1])), np.cumsum(volume, axis=0)))
    result = np.full_like(price, np.nan, dtype=float)
    result[window:] = (
        numerator[window:-1] - numerator[:-window - 1]
    ) / (denominator[window:-1] - denominator[:-window - 1])
    return result


def build_profile_levels(timestamps: np.ndarray, price: np.ndarray, trades_by_asset: dict):
    """Map profiles to strictly later five-minute rows without tick-bar leakage."""
    levels = np.full((len(timestamps), len(ASSETS), PROFILE_TOP_HVN), np.nan, dtype=float)
    metadata = {}
    for asset_index, asset in enumerate(ASSETS):
        info = build_tick_bars(trades_by_asset[asset], TICK_BAR_TRADES)
        prior_end = -1
        cached = np.full(PROFILE_TOP_HVN, np.nan, dtype=float)
        mapped_rows = 0
        first_mapped = None
        for row, decision_start in enumerate(timestamps):
            # Strictly less means even a tick bar ending exactly at the five-minute
            # boundary cannot map to that boundary's decision bar.
            i_end = int(np.searchsorted(info.end_ts, decision_start, side="left"))
            if i_end < PROFILE_LOOKBACK_BARS:
                continue
            if i_end != prior_end:
                window = slice(i_end - PROFILE_LOOKBACK_BARS, i_end)
                ranges = info.high[window] - info.low[window]
                bin_size = max(float(np.mean(ranges)) * PROFILE_ATR_MULTIPLIER, 1.0)
                profile = profile_from_info_bars(
                    info,
                    i_end,
                    lookback_bars=PROFILE_LOOKBACK_BARS,
                    bin_size=bin_size,
                    top_hvn=PROFILE_TOP_HVN,
                )
                cached = np.full(PROFILE_TOP_HVN, np.nan, dtype=float)
                hvn = np.sort(profile.bin_centers[profile.hvn_idx])
                cached[: min(len(hvn), PROFILE_TOP_HVN)] = hvn[:PROFILE_TOP_HVN]
                prior_end = i_end
            levels[row, asset_index] = cached
            if np.any(np.isfinite(cached)):
                mapped_rows += 1
                if first_mapped is None:
                    first_mapped = int(decision_start)
        metadata[asset] = {
            "raw_trades": int(len(trades_by_asset[asset])),
            "completed_300_tick_bars": int(len(info)),
            "mapped_decision_rows": int(mapped_rows),
            "mapped_decision_coverage": float(mapped_rows / len(timestamps)),
            "first_mapped_decision_ts": first_mapped,
            "first_mapped_decision": iso_timestamp(first_mapped) if first_mapped else None,
        }
    return levels, metadata


def trend_state(log_price: np.ndarray, config: dict) -> np.ndarray:
    """Multi-timeframe HMA/EWMA slope trend state, never an MA crossover."""
    hma = hull_moving_average(log_price, config["hma_bars"])
    slow = ewma(log_price, config["ewma_span"])
    lag = config["slope_lag_bars"]
    hma_slope = np.full_like(log_price, np.nan)
    ewma_slope = np.full_like(log_price, np.nan)
    momentum = np.full_like(log_price, np.nan)
    hma_slope[lag:] = hma[lag:] - hma[:-lag]
    ewma_slope[lag:] = slow[lag:] - slow[:-lag]
    momentum[MOMENTUM_BARS:] = log_price[MOMENTUM_BARS:] - log_price[:-MOMENTUM_BARS]
    return (
        (hma_slope > 0.0)
        & (ewma_slope > 0.0)
        & (momentum > 0.0)
        & (log_price > hma)
        & (log_price > slow)
    )


def profile_events(price: np.ndarray, levels: np.ndarray) -> dict:
    """Find breakouts, one-bar acceptance holds, and their original HVN levels."""
    shape = price.shape
    breakout = np.zeros(shape, dtype=bool)
    breakout_level = np.full(shape, np.nan, dtype=float)
    accepted = np.zeros(shape, dtype=bool)
    accepted_level = np.full(shape, np.nan, dtype=float)
    upper_scale = 1.0 + AREA_HALF_WIDTH_BPS / 10_000.0
    lower_scale = 1.0 - AREA_HALF_WIDTH_BPS / 10_000.0
    for row in range(1, len(price)):
        for asset in range(price.shape[1]):
            available = levels[row, asset]
            available = available[np.isfinite(available)]
            if available.size:
                candidates = available[available * upper_scale >= price[row - 1, asset]]
                if candidates.size:
                    level = float(np.min(candidates))
                    if price[row - 1, asset] <= level * upper_scale and price[row, asset] > level * upper_scale:
                        breakout[row, asset] = True
                        breakout_level[row, asset] = level
            if breakout[row - 1, asset]:
                level = breakout_level[row - 1, asset]
                if price[row, asset] >= level * lower_scale:
                    accepted[row, asset] = True
                    accepted_level[row, asset] = level
    return {
        "breakout": breakout,
        "breakout_level": breakout_level,
        "accepted": accepted,
        "accepted_level": accepted_level,
    }


def max_drawdown(curve: list[float]) -> float:
    values = np.asarray(curve, dtype=float)
    return float(np.min(values / np.maximum.accumulate(values) - 1.0))


def simulate_fold(
    price: np.ndarray,
    trend: np.ndarray,
    confirmation: np.ndarray,
    events: dict,
    config: dict,
    start: int,
    end: int,
) -> dict:
    """Run one fold from cash; every decision changes weights one bar later."""
    n_assets = price.shape[1]
    weights = np.zeros(n_assets, dtype=float)
    active = np.zeros(n_assets, dtype=bool)
    held_level = np.full(n_assets, np.nan, dtype=float)
    equity = 1.0
    curve = [equity]
    turnover = 0.0
    entries = 0
    rejection_exits = 0
    trend_exits = 0
    weight_changes = 0
    area_lower_scale = 1.0 - AREA_HALF_WIDTH_BPS / 10_000.0

    for execution in range(start + 1, end):
        decision = execution - 1
        raw_return = price[execution] / price[execution - 1] - 1.0
        equity *= 1.0 + float(np.dot(weights, raw_return))
        curve.append(equity)

        if execution == end - 1:
            closing_turnover = float(np.abs(weights).sum())
            if closing_turnover > 1e-12:
                equity *= 1.0 - COST_RATE * closing_turnover
                turnover += closing_turnover
                weight_changes += 1
                curve.append(equity)
            break

        next_active = active.copy()
        next_level = held_level.copy()
        for asset in range(n_assets):
            if active[asset] and not trend[decision, asset]:
                next_active[asset] = False
                next_level[asset] = np.nan
                trend_exits += 1
            elif (
                active[asset]
                and config["kind"] == "hvn_acceptance"
                and price[decision, asset] < held_level[asset] * area_lower_scale
            ):
                next_active[asset] = False
                next_level[asset] = np.nan
                rejection_exits += 1

        entry_signal = trend[decision] & confirmation[decision]
        if config["kind"] == "hvn_acceptance":
            entry_signal &= events["accepted"][decision]
        for asset in np.flatnonzero(entry_signal & ~next_active):
            next_active[asset] = True
            if config["kind"] == "hvn_acceptance":
                next_level[asset] = events["accepted_level"][decision, asset]
            entries += 1

        desired = np.zeros(n_assets, dtype=float)
        if np.any(next_active):
            desired[next_active] = 1.0 / int(np.sum(next_active))
        traded = float(np.abs(desired - weights).sum())
        if traded > 1e-12:
            equity *= 1.0 - COST_RATE * traded
            turnover += traded
            weight_changes += 1
            curve.append(equity)
        weights = desired
        active = next_active
        held_level = next_level

    return {
        "return": float(equity - 1.0),
        "max_drawdown": max_drawdown(curve),
        "turnover": float(turnover),
        "turnover_cost": float(turnover * COST_RATE),
        "trades": int(entries),
        "rejection_exits": int(rejection_exits),
        "trend_state_exits": int(trend_exits),
        "weight_change_events": int(weight_changes),
    }


def iso_timestamp(timestamp: int | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def coverage_summary(
    timestamps: np.ndarray, price: np.ndarray, levels: np.ndarray, events: dict, evaluation_start: int
) -> dict:
    valid = np.any(np.isfinite(levels), axis=2)
    distance = np.full(price.shape, np.nan, dtype=float)
    for row in range(len(price)):
        for asset in range(price.shape[1]):
            available = levels[row, asset]
            available = available[np.isfinite(available)]
            if available.size:
                distance[row, asset] = float(np.min(np.abs(price[row, asset] / available - 1.0)))
    rows = {}
    evaluation_slice = slice(evaluation_start, None)
    for asset_index, asset in enumerate(ASSETS):
        valid_eval = valid[evaluation_slice, asset_index]
        distance_eval = distance[evaluation_slice, asset_index]
        rows[asset] = {
            "evaluation_rows": int(len(valid_eval)),
            "valid_profile_rows": int(np.sum(valid_eval)),
            "valid_profile_coverage": float(np.mean(valid_eval)),
            "near_hvn_area_rows": int(np.sum(distance_eval <= AREA_HALF_WIDTH_BPS / 10_000.0)),
            "near_hvn_area_coverage": float(np.mean(distance_eval <= AREA_HALF_WIDTH_BPS / 10_000.0)),
            "breakout_events": int(np.sum(events["breakout"][evaluation_slice, asset_index])),
            "accepted_hold_events": int(np.sum(events["accepted"][evaluation_slice, asset_index])),
        }
    return {
        "evaluation_start_index": int(evaluation_start),
        "evaluation_start_ts": int(timestamps[evaluation_start]),
        "evaluation_start": iso_timestamp(int(timestamps[evaluation_start])),
        "by_asset": rows,
    }


def build_study() -> dict:
    timestamps, price, volume, flow, trades_by_asset, raw_bars = load_market()
    levels, profile_metadata = build_profile_levels(timestamps, price, trades_by_asset)
    events = profile_events(price, levels)
    log_price = np.log(price)
    flow_mean = trailing_mean(flow, FLOW_WINDOW)
    vwap = preceding_vwap(price, volume, VWAP_WINDOW)
    confirmation_on = (flow_mean >= FLOW_THRESHOLD) & (price >= vwap)
    confirmation_off = np.ones_like(price, dtype=bool)

    valid_all_profiles = np.all(np.any(np.isfinite(levels), axis=2), axis=1)
    valid_indices = np.flatnonzero(valid_all_profiles)
    if valid_indices.size == 0:
        raise RuntimeError("No decision row has a valid completed profile for every asset")
    max_feature_warmup = max(
        max(config["ewma_span"], config["hma_bars"] + int(np.sqrt(config["hma_bars"])))
        + config["slope_lag_bars"]
        for config in CONFIGURATIONS
    )
    evaluation_start = max(int(valid_indices[0]) + 2, max_feature_warmup, VWAP_WINDOW, FLOW_WINDOW)
    boundaries = np.linspace(evaluation_start, len(timestamps), 4, dtype=int)
    folds = [
        {
            "fold": number + 1,
            "start_index": int(boundaries[number]),
            "end_index": int(boundaries[number + 1]),
            "start_ts": int(timestamps[boundaries[number]]),
            "end_ts": int(timestamps[boundaries[number + 1] - 1]),
            "start": iso_timestamp(int(timestamps[boundaries[number]])),
            "end": iso_timestamp(int(timestamps[boundaries[number + 1] - 1])),
        }
        for number in range(3)
    ]

    trend_cache = {}
    rows = []
    for config in CONFIGURATIONS:
        key = (config["hma_bars"], config["ewma_span"], config["slope_lag_bars"])
        if key not in trend_cache:
            trend_cache[key] = trend_state(log_price, config)
        confirmation = confirmation_on if config["require_flow_vwap"] else confirmation_off
        fold_results = [
            simulate_fold(
                price,
                trend_cache[key],
                confirmation,
                events,
                config,
                fold["start_index"],
                fold["end_index"],
            )
            for fold in folds
        ]
        returns = [fold["return"] for fold in fold_results]
        drawdowns = [fold["max_drawdown"] for fold in fold_results]
        rows.append(
            {
                "configuration": dict(config),
                "folds": fold_results,
                "mean_return": float(np.mean(returns)),
                "positive_folds": int(sum(value > 0.0 for value in returns)),
                "worst_fold_drawdown": float(min(drawdowns)),
                "total_turnover": float(sum(fold["turnover"] for fold in fold_results)),
                "total_trades": int(sum(fold["trades"] for fold in fold_results)),
                "accept": bool(all(value > 0.0 for value in returns) and min(drawdowns) >= -0.20),
            }
        )

    by_name = {row["configuration"]["name"]: row for row in rows}
    for row in rows:
        control_name = row["configuration"]["matched_control"]
        if control_name is None:
            row["comparison_to_control"] = None
            continue
        control = by_name[control_name]
        deltas = [
            result["return"] - baseline["return"]
            for result, baseline in zip(row["folds"], control["folds"])
        ]
        row["comparison_to_control"] = {
            "control": control_name,
            "fold_return_deltas": [float(value) for value in deltas],
            "mean_return_delta": float(row["mean_return"] - control["mean_return"]),
            "lower_total_turnover": bool(row["total_turnover"] < control["total_turnover"]),
            "beats_control_all_folds": bool(all(value > 0.0 for value in deltas)),
        }

    accepted_profiles = [
        row["configuration"]["name"]
        for row in rows
        if row["configuration"]["kind"] == "hvn_acceptance" and row["accept"]
    ]
    improved_profiles = [
        row["configuration"]["name"]
        for row in rows
        if row["configuration"]["kind"] == "hvn_acceptance"
        and row["comparison_to_control"]["mean_return_delta"] > 0.0
    ]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_profiles) + " passed all three folds after costs."
        if accepted_profiles
        else "REJECT: no HVN-acceptance configuration had positive after-cost return in all three chronological folds with worst-fold drawdown no deeper than -20%."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "common_five_minute_bars": int(len(timestamps)),
            "start_ts": int(timestamps[0]),
            "end_ts": int(timestamps[-1]),
            "start": iso_timestamp(int(timestamps[0])),
            "end": iso_timestamp(int(timestamps[-1])),
            "raw_five_minute_bars_by_asset": {
                asset: int(len(raw_bars[asset][0])) for asset in ASSETS
            },
        },
        "protocol": {
            "source": "Local Kraken raw trades for BTC, ETH, SOL, and HYPE.",
            "five_minute_bars": "Raw prints are grouped into Unix-aligned five-minute intervals. Price is raw-trade VWAP, volume is summed base volume, and flow is buyer-minus-seller initiated volume divided by total volume.",
            "profile_construction": "For each asset, build_tick_bars(raw_trades, 300) drops the incomplete trailing tick bar. Each profile uses typical-price volume from the preceding 48 completed 300-tick bars, profile_from_info_bars, three strongest local-max HVNs, and a causal bin width max(1 quote unit, 0.25 times the mean high-low range of those same 48 bars).",
            "profile_mapping": "A profile ending at time u maps only to five-minute decision rows whose interval start is strictly later than u. searchsorted(..., side='left') excludes tick bars ending on the decision boundary. No in-progress tick bar, later tick bar, or future-derived bin width is used.",
            "hvn_area": f"Each HVN is an area extending {AREA_HALF_WIDTH_BPS:.0f} bps on either side. A breakout closes above the upper edge after the prior close was not above it; acceptance requires the next completed five-minute close to remain above the lower edge of that same HVN. A held position goes risk-off when a later completed close rejects below that lower edge.",
            "trend_state": "HMA and EWMA slopes over their fixed lags must both be positive; 1-hour log momentum must be positive and price must exceed each average. HMA and EWMA are never compared with each other: no moving-average crossover condition exists.",
            "optional_confirmation": f"Confirmed variants require the completed decision price to be at or above the preceding {VWAP_WINDOW * 5}-minute raw VWAP and the trailing {FLOW_WINDOW * 5}-minute signed-flow mean to be at least {FLOW_THRESHOLD:.2f}.",
            "decision_timing": "Signals from completed five-minute decision bar t execute at raw VWAP of t+1. Existing weights alone earn the t-to-t+1 raw-VWAP return, so neither entries nor exits receive same-bar execution.",
            "portfolio": "Long-only equal weight among active assets, otherwise cash. Trend controls enter on trend permission; matched HVN variants additionally require breakout acceptance and retain the accepted HVN as their rejection/risk-off level.",
            "cost_bps_per_unit_one_way_turnover": COST_BPS_PER_UNIT_TURNOVER,
            "folds": "Three contiguous chronological folds; each independently starts from cash and force-closes at its last raw-VWAP observation.",
            "selection": "All eight fixed configurations (four controls and four matched HVN variants) are evaluated unchanged in every fold; no fold selects or tunes a rule.",
            "acceptance_rule": "Accept a fixed HVN configuration only when all three fold returns are positive after 10 bps per unit one-way turnover and its worst fold maximum drawdown is no deeper than -20%.",
        },
        "profile_parameters": {
            "tick_bar_trades": TICK_BAR_TRADES,
            "lookback_completed_tick_bars": PROFILE_LOOKBACK_BARS,
            "top_hvn": PROFILE_TOP_HVN,
            "atr_bin_multiplier": PROFILE_ATR_MULTIPLIER,
            "minimum_bin_size_quote_units": 1.0,
            "area_half_width_bps": AREA_HALF_WIDTH_BPS,
        },
        "profile_sources": profile_metadata,
        "profile_feature_coverage": coverage_summary(
            timestamps, price, levels, events, evaluation_start
        ),
        "folds": folds,
        "rows": rows,
        "accepted_hvn_configurations": accepted_profiles,
        "hvn_configurations_with_positive_mean_delta_vs_control": improved_profiles,
        "conclusion": conclusion,
    }


def markdown_report(study: dict) -> str:
    protocol = study["protocol"]
    lines = [
        "# HVN Acceptance/Rejection Trend Study",
        "",
        "## Objective",
        "",
        "Test whether causal 300-tick HVN structure improves a multi-timeframe raw-trade momentum program. HMA/EWMA slopes define trend; the profile only supplies location, acceptance, and rejection/risk-off information. No moving-average crossover is calculated.",
        "",
        "## Data and causal protocol",
        "",
        f"- Universe: {', '.join(study['data']['assets'])}. Dataset: {study['data']['common_five_minute_bars']} common five-minute rows from {study['data']['start']} through {study['data']['end']}.",
        f"- Source and bar construction: {protocol['source']} {protocol['five_minute_bars']}",
        f"- Profile construction: {protocol['profile_construction']}",
        f"- Leakage control: {protocol['profile_mapping']}",
        f"- HVN acceptance/rejection: {protocol['hvn_area']}",
        f"- Trend: {protocol['trend_state']}",
        f"- Optional flow/VWAP gate: {protocol['optional_confirmation']}",
        f"- Execution: {protocol['decision_timing']}",
        f"- Portfolio: {protocol['portfolio']}",
        f"- Costs and folds: {protocol['cost_bps_per_unit_one_way_turnover']:.0f} bps per unit of one-way turnover; {protocol['folds']}",
        f"- Predefinition: {protocol['selection']}",
        "",
        "## Profile construction and coverage",
        "",
        "`build_tick_bars(..., 300)` forms non-overlapping 300-print bars and drops each asset's incomplete tail. At each five-minute row, the runner finds the last tick bar ending strictly before that row's interval start. It forms the profile only from the 48 completed bars ending there. The ATR-like bin width and volume histogram therefore share the same causal window.",
        "",
        "| Asset | Raw trades | Completed 300-tick bars | Mapped decision rows | Mapping coverage | First mapped decision |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for asset in study["data"]["assets"]:
        source = study["profile_sources"][asset]
        lines.append(
            f"| {asset} | {source['raw_trades']} | {source['completed_300_tick_bars']} | {source['mapped_decision_rows']} | {source['mapped_decision_coverage']:.2%} | {source['first_mapped_decision']} |"
        )
    lines += [
        "",
        "Coverage below is restricted to the common evaluation period. `Near HVN` means the decision raw VWAP is inside any fixed ±10 bps HVN area; breakout and accepted-hold counts are raw profile events before trend/confirmation gates.",
        "",
        "| Asset | Evaluation rows | Valid profile rows | Profile coverage | Near-HVN rows / coverage | Breakouts | Accepted holds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for asset in study["data"]["assets"]:
        coverage = study["profile_feature_coverage"]["by_asset"][asset]
        lines.append(
            f"| {asset} | {coverage['evaluation_rows']} | {coverage['valid_profile_rows']} | {coverage['valid_profile_coverage']:.2%} | {coverage['near_hvn_area_rows']} / {coverage['near_hvn_area_coverage']:.2%} | {coverage['breakout_events']} | {coverage['accepted_hold_events']} |"
        )

    lines += [
        "",
        "## Fixed configurations",
        "",
        "The four controls quantify the corresponding trend program without profile timing. Each HVN row changes only the entry and risk-off layers: it enters after one-bar acceptance of a crossed HVN and exits on rejection below the accepted area's lower edge or loss of trend.",
        "",
        "| Configuration | Type | HMA | EWMA | Slope lag | Flow + preceding VWAP | Matched control |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in study["rows"]:
        config = row["configuration"]
        lines.append(
            f"| {config['name']} | {config['kind']} | {config['hma_bars'] * 5 // 60}h ({config['hma_bars']}) | {config['ewma_span'] * 5 // 60}h ({config['ewma_span']}) | {config['slope_lag_bars'] * 5}m | {'yes' if config['require_flow_vwap'] else 'no'} | {config['matched_control'] or '—'} |"
        )

    lines += [
        "",
        "## Chronological folds",
        "",
        "| Fold | Start from cash | Forced close |",
        "|---|---|---|",
    ]
    for fold in study["folds"]:
        lines.append(f"| {fold['fold']} | {fold['start']} | {fold['end']} |")

    lines += [
        "",
        "## Results after costs",
        "",
        "| Configuration | Fold 1 return / MDD / turnover / trades | Fold 2 return / MDD / turnover / trades | Fold 3 return / MDD / turnover / trades | Mean return | Positive folds | Worst MDD | Total turnover | Total trades | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in study["rows"]:
        folds = " | ".join(
            f"{fold['return']:.2%} / {fold['max_drawdown']:.2%} / {fold['turnover']:.2f}x / {fold['trades']}"
            for fold in row["folds"]
        )
        lines.append(
            f"| {row['configuration']['name']} | {folds} | {row['mean_return']:.2%} | {row['positive_folds']}/3 | {row['worst_fold_drawdown']:.2%} | {row['total_turnover']:.2f}x | {row['total_trades']} | {'ACCEPT' if row['accept'] else 'REJECT'} |"
        )

    lines += [
        "",
        "## Incremental profile comparison",
        "",
        "This comparison is diagnostic, not an extra acceptance gate. Positive deltas mean the HVN acceptance/rejection version outperformed its otherwise matched trend control after identical turnover costs.",
        "",
        "| HVN configuration | Fold return deltas vs control | Mean delta | Lower turnover | Beat control in all folds |",
        "|---|---:|---:|---|---|",
    ]
    for row in study["rows"]:
        comparison = row["comparison_to_control"]
        if comparison is None:
            continue
        deltas = " / ".join(f"{value:+.2%}" for value in comparison["fold_return_deltas"])
        lines.append(
            f"| {row['configuration']['name']} | {deltas} | {comparison['mean_return_delta']:+.2%} | {'yes' if comparison['lower_total_turnover'] else 'no'} | {'yes' if comparison['beats_control_all_folds'] else 'no'} |"
        )

    improved = study["hvn_configurations_with_positive_mean_delta_vs_control"]
    lines += [
        "",
        "## Acceptance decision",
        "",
        protocol["acceptance_rule"],
        "",
        f"**{study['conclusion']}**",
        "",
        "Profile variants with positive mean-return delta versus their controls: "
        + (", ".join(improved) if improved else "none")
        + ". This does not override the three-positive-fold acceptance rule.",
        "",
        "The companion JSON retains every fold's return, maximum drawdown, turnover, turnover cost, trades, rejection exits, trend exits, and weight-change events, plus causal profile-source counts and feature coverage.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    study = build_study()
    (HERE / "hvn_acceptance_study.json").write_text(json.dumps(study, indent=2) + "\n")
    (HERE / "HVN_ACCEPTANCE_STUDY.md").write_text(markdown_report(study))
    print(
        json.dumps(
            {
                "conclusion": study["conclusion"],
                "fixed_configurations": len(study["rows"]),
                "evaluation_start": study["profile_feature_coverage"]["evaluation_start"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
