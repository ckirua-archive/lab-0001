#!/usr/bin/env python3
"""Single predeclared buffered defensive-rail replay.

This is deliberately one configuration, not a sweep.  It preserves the upstream
profile-momentum score and corrected holdings ledger while making marked
acceptance-rail breaches actionable at the following bar's VWAP.
"""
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
REBALANCE_BARS = 576
VOL_WINDOW = 288
CORRELATION_WINDOW = 576
EDGE_WINDOW = 288
FAST_MOMENTUM = 48
SLOW_MOMENTUM = 288
COST_BPS_PER_UNIT_TURNOVER = 10.0
STARTING_EQUITY_USD = 100.0
ANNUAL_BARS = 365.0 * 24.0 * 12.0
TOLERANCE = 1e-10

# The only configuration evaluated. Acceptance rails and scheduled target
# buffers are distinct by construction.
CONFIGURATION = {
    "name": "buffered_overlay_defensive",
    "upstream_score": "corrected_overlay_defensive",
    "annual_volatility_target": 0.24,
    "acceptance_rails": {
        "single_asset": 0.30,
        "gross": 0.70,
        "absolute_net": 0.30,
    },
    "scheduled_target_buffers": {
        "single_asset": 0.285,
        "gross": 0.665,
        "absolute_net": 0.285,
    },
    "drawdown_soft": -0.06,
    "drawdown_hard": -0.12,
    "drawdown_floor": 0.25,
    "correlation_strength": 1.00,
    "edge_tilt": 0.35,
    "edge_gate": -0.25,
    "inventory_step": 0.12,
    "profile_completed_tick_bars": PROFILE_BARS,
    "trades_per_tick_bar": TICK_BAR_TRADES,
    "scheduled_decision_bars": REBALANCE_BARS,
    "execution_lag_bars": 1,
    "one_way_cost_bps": COST_BPS_PER_UNIT_TURNOVER,
}


def iso_timestamp(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def as_weights(values):
    return {asset: float(values[i]) for i, asset in enumerate(ASSETS)}


def exposure(values):
    absolute = np.abs(values)
    return {
        "gross": float(absolute.sum()),
        "absolute_net": abs(float(values.sum())),
        "single_asset": float(absolute.max()),
    }


def rolling_profile_state(info):
    """Center and dispersion from exactly 48 prior completed 300-trade bars."""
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
    """Load local raw trades and construct aligned five-minute VWAP close marks."""
    five_minute = []
    profiles = []
    trade_counts = {}
    tick_bar_counts = {}
    for asset in ASSETS:
        trades = load_trades(asset, source="local", limit=None)
        trade_counts[asset] = int(len(trades))
        bucket_open = (trades.ts // BAR_SECONDS).astype(np.int64) * BAR_SECONDS
        bucket_opens, starts = np.unique(bucket_open, return_index=True)
        bar_volume = np.add.reduceat(trades.volume, starts)
        bar_vwap = np.add.reduceat(trades.price * trades.volume, starts) / bar_volume
        five_minute.append((bucket_opens, bar_vwap))

        info = build_tick_bars(trades, TICK_BAR_TRADES)
        center, dispersion = rolling_profile_state(info)
        profiles.append((info.end_ts.copy(), center, dispersion))
        tick_bar_counts[asset] = int(len(info))
        del trades, info

    bucket_opens = five_minute[0][0]
    for asset_bucket_opens, _ in five_minute[1:]:
        bucket_opens = np.intersect1d(bucket_opens, asset_bucket_opens)
    price = np.column_stack([
        values[np.searchsorted(asset_bucket_opens, bucket_opens)]
        for asset_bucket_opens, values in five_minute
    ])

    # A bar's VWAP and every decision based on it exist only at its close.
    close_timestamps = bucket_opens + BAR_SECONDS
    profile_center = np.full_like(price, np.nan)
    profile_dispersion = np.full_like(price, np.nan)
    for column, (end_ts, center, dispersion) in enumerate(profiles):
        # A tick bar is visible only when its final print is at/before the close.
        indices = np.searchsorted(end_ts, close_timestamps, side="right") - 1
        valid = indices >= 0
        profile_center[valid, column] = center[indices[valid]]
        profile_dispersion[valid, column] = dispersion[indices[valid]]
    return close_timestamps, price, profile_center, profile_dispersion, trade_counts, tick_bar_counts


def causal_signal(price, profile_center, profile_dispersion):
    """Build signals first, then estimate edge only from 288 matured payoffs."""
    log_price = np.log(price)
    returns = np.zeros_like(log_price)
    returns[1:] = np.diff(log_price, axis=0)
    direction = np.zeros_like(price)
    strength = np.zeros_like(price)
    edge_z = np.zeros_like(price)
    strategy_payoff = np.full_like(price, np.nan)

    # The first signal needs 288 completed return bars. Its payoff matures on
    # the following close; 288 such outcomes are available at edge_start.
    signal_start = max(SLOW_MOMENTUM, VOL_WINDOW)
    edge_start = signal_start + EDGE_WINDOW
    for row in range(signal_start, len(price)):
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

        if row > signal_start:
            # At close t, direction[t-1] and the completed t return are known.
            strategy_payoff[row] = direction[row - 1] * returns[row]
        if row >= edge_start:
            edge_sample = strategy_payoff[row - EDGE_WINDOW + 1 : row + 1]
            if len(edge_sample) != EDGE_WINDOW or not np.all(np.isfinite(edge_sample)):
                raise RuntimeError("edge estimate attempted before all strategy payoffs matured")
            edge_mean = np.mean(edge_sample, axis=0)
            edge_stderr = np.std(edge_sample, axis=0, ddof=1) / np.sqrt(EDGE_WINDOW)
            edge_z[row] = np.clip(edge_mean / np.maximum(edge_stderr, 1e-12), -2.0, 2.0)

    # Preserve the predeclared fold boundary while guaranteeing its opening
    # decision has a complete edge history and covariance window.
    start = max(edge_start, CORRELATION_WINDOW + 1)
    return returns, direction, strength, edge_z, start


def trailing_covariance(returns, row):
    sample = returns[row - CORRELATION_WINDOW + 1 : row + 1]
    return np.cov(sample, rowvar=False, ddof=1)


def raw_weights(direction, strength, covariance):
    volatility = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    score = direction * strength / volatility
    gross = np.abs(score).sum()
    return score / gross if gross > 0.0 else np.zeros_like(score)


def enforce_net_cap(weights, cap):
    """Meet an absolute-net cap by reducing only the net-contributing side."""
    net = float(weights.sum())
    if abs(net) <= cap + 1e-12:
        return weights, False
    adjusted = weights.copy()
    if net > 0.0:
        positive = adjusted > 0.0
        positive_total = adjusted[positive].sum()
        negative_total = -adjusted[adjusted < 0.0].sum()
        adjusted[positive] *= (negative_total + cap) / positive_total
    else:
        negative = adjusted < 0.0
        negative_total = -adjusted[negative].sum()
        positive_total = adjusted[adjusted > 0.0].sum()
        adjusted[negative] *= (positive_total + cap) / negative_total
    return adjusted, True


def reduce_to_caps(weights, caps):
    """Cap exposures using reductions only; signs cannot change."""
    target = np.sign(weights) * np.minimum(np.abs(weights), caps["single_asset"])
    gross = float(np.abs(target).sum())
    if gross > caps["gross"]:
        target *= caps["gross"] / gross
    target, _ = enforce_net_cap(target, caps["absolute_net"])
    return target


def scheduled_target(raw, current, covariance, edge, drawdown, events):
    """Frozen defensive overlay with 95% buffers only at scheduled decisions."""
    desired = raw.copy()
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
            penalty[i] += CONFIGURATION["correlation_strength"] * correlated_weight
        if np.any(penalty > 1.0 + 1e-12):
            events["correlation_control"] += 1
    desired /= penalty

    edge_multiplier = np.where(
        edge >= CONFIGURATION["edge_gate"],
        np.clip(1.0 + CONFIGURATION["edge_tilt"] * edge, 0.35, 1.35),
        0.0,
    )
    desired *= edge_multiplier

    portfolio_sigma = float(np.sqrt(max(desired @ covariance @ desired, 0.0)))
    target_bar_sigma = CONFIGURATION["annual_volatility_target"] / np.sqrt(ANNUAL_BARS)
    if portfolio_sigma > 0.0:
        scale = min(1.0, target_bar_sigma / portfolio_sigma)
        if scale < 1.0 - 1e-12:
            events["volatility_target"] += 1
        desired *= scale

    if drawdown <= CONFIGURATION["drawdown_soft"]:
        span = CONFIGURATION["drawdown_soft"] - CONFIGURATION["drawdown_hard"]
        dd_scale = np.clip((drawdown - CONFIGURATION["drawdown_hard"]) / span, 0.0, 1.0)
        dd_scale = CONFIGURATION["drawdown_floor"] + (1.0 - CONFIGURATION["drawdown_floor"]) * dd_scale
        desired *= dd_scale
        events["drawdown_derisk"] += 1

    buffers = CONFIGURATION["scheduled_target_buffers"]
    before = desired.copy()
    desired = np.sign(desired) * np.minimum(np.abs(desired), buffers["single_asset"])
    if np.any(np.abs(before) > buffers["single_asset"] + 1e-12):
        events["scheduled_single_asset_buffer"] += 1
    gross = float(np.abs(desired).sum())
    if gross > buffers["gross"]:
        desired *= buffers["gross"] / gross
        events["scheduled_gross_buffer"] += 1
    desired, net_hit = enforce_net_cap(desired, buffers["absolute_net"])
    if net_hit:
        events["scheduled_absolute_net_buffer"] += 1

    # Same-sign increases are paced. A requested sign flip first liquidates.
    target = desired.copy()
    for i in range(len(target)):
        if target[i] == 0.0 or np.sign(target[i]) != np.sign(current[i]):
            if current[i] != 0.0 and target[i] != 0.0:
                target[i] = 0.0
                events["inventory_sign_liquidation"] += 1
            continue
        increase = abs(target[i]) - abs(current[i])
        if increase > CONFIGURATION["inventory_step"]:
            target[i] = np.sign(target[i]) * (abs(current[i]) + CONFIGURATION["inventory_step"])
            events["inventory_step_cap"] += 1

    # Pacing can change the mix, so re-assert scheduled buffers.
    target = reduce_to_caps(target, buffers)
    return target


def simulate(timestamps, price, returns, direction, strength, edge_z, start, end):
    rails = CONFIGURATION["acceptance_rails"]
    holdings = np.zeros(len(ASSETS))
    cash = STARTING_EQUITY_USD
    equity = cash
    weights = np.zeros(len(ASSETS))
    peak = equity
    turnover_total = 0.0
    terminal_turnover = 0.0
    cost_usd = 0.0
    peak_exposure = {key: 0.0 for key in rails}
    equity_points = []
    post_cost_drawdown_points = []
    violations = []
    queued_reductions = []
    order_executions = []
    pending_order = None
    hard_risk_off = False
    rebalance_count = 0
    trade_count = 0
    events = {
        "volatility_target": 0,
        "scheduled_single_asset_buffer": 0,
        "scheduled_gross_buffer": 0,
        "scheduled_absolute_net_buffer": 0,
        "drawdown_derisk": 0,
        "correlation_control": 0,
        "inventory_step_cap": 0,
        "inventory_sign_liquidation": 0,
        "hard_risk_off": 0,
        "scheduled_decision_suppressed_by_pending_reduction": 0,
    }

    def next_timestamp(row):
        return iso_timestamp(timestamps[row + 1]) if row < end else None

    def new_reduction(row, phase, kind, target, trigger):
        nonlocal pending_order
        queue_id = len(queued_reductions) + 1
        record = {
            "queue_id": queue_id,
            "kind": kind,
            "queued_at": iso_timestamp(timestamps[row]),
            "queued_phase": phase,
            "scheduled_fill": next_timestamp(row),
            "trigger": trigger,
            "weights_when_queued": as_weights(weights),
            "queued_target_weights": as_weights(target),
            "queued_target_exposure": exposure(target),
            "status": "queued" if row < end else "superseded_by_terminal_liquidation",
        }
        queued_reductions.append(record)
        if row < end:
            pending_order = {
                "kind": kind,
                "target": target.copy(),
                "decision_row": row,
                "queue_id": queue_id,
            }
        return queue_id

    def ensure_reduction(row, phase, kind, trigger):
        """Queue or strengthen one next-bar reduction; never add risk."""
        nonlocal pending_order
        requested = np.zeros(len(ASSETS)) if kind == "hard_drawdown" else reduce_to_caps(weights, rails)
        if pending_order is None or pending_order["kind"] == "scheduled":
            return new_reduction(row, phase, kind, requested, trigger)

        # A second check at the same timestamp may only make the already queued
        # risk order smaller. Hard risk-off dominates a rail reduction.
        existing = pending_order["target"]
        if kind == "hard_drawdown":
            combined = np.zeros(len(ASSETS))
            pending_order["kind"] = kind
            queued_reductions[pending_order["queue_id"] - 1]["kind"] = kind
        else:
            combined = np.zeros(len(ASSETS))
            same_sign = np.sign(existing) == np.sign(requested)
            combined[same_sign] = np.sign(existing[same_sign]) * np.minimum(
                np.abs(existing[same_sign]), np.abs(requested[same_sign])
            )
            combined = reduce_to_caps(combined, rails)
        pending_order["target"] = combined
        queued = queued_reductions[pending_order["queue_id"] - 1]
        queued["queued_target_weights"] = as_weights(combined)
        queued["queued_target_exposure"] = exposure(combined)
        queued.setdefault("additional_triggers", []).append(trigger)
        return pending_order["queue_id"]

    def record_point(row, phase, order_kind=None, point_cost=0.0):
        nonlocal peak, hard_risk_off
        ledger_equity = cash + float(holdings.sum())
        if not np.isclose(equity, ledger_equity, rtol=0.0, atol=1e-10):
            raise RuntimeError("cash and dollar holdings do not reconcile to equity")
        peak = max(peak, equity)
        drawdown = equity / peak - 1.0
        current_exposure = exposure(weights)
        for key, value in current_exposure.items():
            peak_exposure[key] = max(peak_exposure[key], value)

        point = {
            "timestamp": iso_timestamp(timestamps[row]),
            "phase": phase,
            "equity_usd": float(equity),
            "cash_usd": float(cash),
            "holdings_usd": as_weights(holdings),
            "weights": as_weights(weights),
            "drawdown": float(drawdown),
            "gross_exposure": current_exposure["gross"],
            "absolute_net_exposure": current_exposure["absolute_net"],
            "single_asset_exposure": current_exposure["single_asset"],
        }
        if order_kind is not None:
            point["order_kind"] = order_kind
            point["cost_usd"] = float(point_cost)
        equity_points.append(point)
        if phase == "post_cost":
            post_cost_drawdown_points.append({
                "timestamp": point["timestamp"],
                "order_kind": order_kind,
                "cost_usd": float(point_cost),
                "equity_usd": float(equity),
                "drawdown": float(drawdown),
            })

        if drawdown <= CONFIGURATION["drawdown_hard"] and not hard_risk_off:
            hard_risk_off = True
            events["hard_risk_off"] += 1
            if np.any(np.abs(weights) > 1e-15):
                ensure_reduction(
                    row,
                    phase,
                    "hard_drawdown",
                    {"drawdown": float(drawdown), "threshold": CONFIGURATION["drawdown_hard"]},
                )

        # Costs change the equity denominator but never the dollar holdings.
        # Therefore this same check must run both at marks and immediately
        # after every charged fill.
        breaches = {}
        for key, value in current_exposure.items():
            if value > rails[key] + TOLERANCE:
                breaches[key] = {
                    "observed": value,
                    "rail": rails[key],
                    "excess": float(value - rails[key]),
                }
        if breaches:
            violation = {
                "violation_id": len(violations) + 1,
                "timestamp": point["timestamp"],
                "phase": phase,
                "breaches": breaches,
                "weights": as_weights(weights),
            }
            violations.append(violation)
            kind = "hard_drawdown" if hard_risk_off else "rail_breach"
            queue_id = ensure_reduction(
                row,
                phase,
                kind,
                {"violation_id": violation["violation_id"], "breaches": breaches},
            )
            violation["queued_reduction_id"] = queue_id
        return drawdown

    def execute_order(row, order):
        nonlocal holdings, cash, weights, equity, turnover_total, cost_usd, trade_count
        before_equity = equity
        before_weights = weights.copy()
        before_holdings = holdings.copy()
        before_cash = cash
        if order["kind"] == "scheduled":
            target = order["target"].copy()
        elif order["kind"] == "hard_drawdown":
            target = np.zeros(len(ASSETS))
        else:
            # The queued instruction is a ceiling. Re-evaluate only to prevent a
            # price drift from turning any leg into an increase at the fill.
            target = np.zeros(len(ASSETS))
            same_sign = np.sign(before_weights) == np.sign(order["target"])
            target[same_sign] = np.sign(before_weights[same_sign]) * np.minimum(
                np.abs(before_weights[same_sign]), np.abs(order["target"][same_sign])
            )
            target = reduce_to_caps(target, rails)

        # Orders specify dollar notionals at current pre-cost equity. A leg
        # whose requested weight is unchanged retains exactly the same dollars;
        # the fee comes from cash and therefore changes post-cost weights.
        target_holdings = target * before_equity
        dollar_trades = target_holdings - before_holdings
        traded_notional = float(np.abs(dollar_trades).sum())
        turnover = traded_notional / before_equity
        charge = traded_notional * COST_BPS_PER_UNIT_TURNOVER / 10_000.0
        holdings = target_holdings
        cash -= float(dollar_trades.sum()) + charge
        equity = cash + float(holdings.sum())
        weights = holdings / equity
        if turnover > 1e-12:
            turnover_total += turnover
            cost_usd += charge
            trade_count += 1

        execution = {
            "fill_timestamp": iso_timestamp(timestamps[row]),
            "order_kind": order["kind"],
            "decision_timestamp": iso_timestamp(timestamps[order["decision_row"]]),
            "pre_cost_equity_usd": float(before_equity),
            "before_cash_usd": float(before_cash),
            "before_holdings_usd": as_weights(before_holdings),
            "before_weights": as_weights(before_weights),
            "requested_target_weights": as_weights(target),
            "filled_holdings_usd": as_weights(holdings),
            "filled_target_weights": as_weights(weights),
            "post_cost_cash_usd": float(cash),
            "turnover": turnover,
            "traded_notional_usd": traded_notional,
            "cost_usd": float(charge),
            "post_cost_equity_usd": float(equity),
        }
        if "queue_id" in order:
            execution["queue_id"] = order["queue_id"]
            queued = queued_reductions[order["queue_id"] - 1]
            queued["status"] = "executed"
            queued["fill_timestamp"] = execution["fill_timestamp"]
            queued["filled_target_weights"] = execution["filled_target_weights"]
            queued["filled_holdings_usd"] = execution["filled_holdings_usd"]
            queued["turnover"] = turnover
            queued["cost_usd"] = float(charge)
        order_executions.append(execution)
        if turnover > 1e-12:
            record_point(row, "post_cost", order["kind"], charge)
        return turnover

    # Record the fold's completed opening close while it is still exactly $100
    # cash, then decide the opening target for the next five-minute close.
    record_point(start, "market_mark")
    covariance = trailing_covariance(returns, start)
    raw = raw_weights(direction[start], strength[start], covariance)
    opening_target = scheduled_target(raw, weights, covariance, edge_z[start], 0.0, events)
    pending_order = {"kind": "scheduled", "target": opening_target, "decision_row": start}
    rebalance_count += 1

    for row in range(start + 1, end + 1):
        # Detach the prior-bar instruction before this mark so a newly observed
        # breach can queue a distinct order for row+1.
        due_order = pending_order
        pending_order = None

        # Old dollar holdings own the complete move into this bar's VWAP.
        # Cash is unchanged and weights drift without any free rebalance.
        price_ratio = price[row] / price[row - 1]
        holdings *= price_ratio
        equity = cash + float(holdings.sum())
        weights = holdings / equity
        drawdown = record_point(row, "market_mark")

        # The detached order was fixed after the prior completed bar and fills
        # now, after old holdings have owned the move into this VWAP.
        if due_order is not None:
            execute_order(row, due_order)
            drawdown = equity / peak - 1.0

        if row == end:
            break

        if hard_risk_off:
            if np.any(np.abs(weights) > 1e-15) and pending_order is None:
                new_reduction(
                    row,
                    "post_execution_state",
                    "hard_drawdown",
                    np.zeros(len(ASSETS)),
                    {"drawdown": float(drawdown), "threshold": CONFIGURATION["drawdown_hard"]},
                )
        elif (row - start) % REBALANCE_BARS == 0:
            rebalance_count += 1
            if pending_order is None:
                covariance = trailing_covariance(returns, row)
                raw = raw_weights(direction[row], strength[row], covariance)
                target = scheduled_target(raw, weights, covariance, edge_z[row], drawdown, events)
                pending_order = {"kind": "scheduled", "target": target, "decision_row": row}
            else:
                # The fixed decision clock still fires, but a breach response is
                # only allowed to reduce risk and therefore dominates this fill.
                events["scheduled_decision_suppressed_by_pending_reduction"] += 1

    if pending_order is not None and "queue_id" in pending_order:
        queued_reductions[pending_order["queue_id"] - 1]["status"] = "superseded_by_terminal_liquidation"

    # Final VWAP liquidation is mandatory, charged, and enters the drawdown path.
    if np.any(np.abs(weights) > 1e-15):
        terminal_order = {"kind": "terminal_liquidation", "target": np.zeros(len(ASSETS)), "decision_row": end}
        terminal_turnover = execute_order(end, terminal_order)

    drawdowns = np.asarray([point["drawdown"] for point in equity_points], dtype=float)
    phase_counts = {
        "market_mark": sum(point["phase"] == "market_mark" for point in equity_points),
        "post_cost": sum(point["phase"] == "post_cost" for point in equity_points),
    }
    terminal_execution = next(
        (item for item in reversed(order_executions) if item["order_kind"] == "terminal_liquidation"),
        None,
    )
    return {
        "ending_equity_usd": float(equity),
        "return": float(equity / STARTING_EQUITY_USD - 1.0),
        "max_drawdown": float(drawdowns.min()) if len(drawdowns) else 0.0,
        "total_turnover": float(turnover_total),
        "terminal_liquidation": {
            "executed": terminal_execution is not None,
            "timestamp": iso_timestamp(timestamps[end]),
            "turnover": float(terminal_turnover),
            "cost_usd": 0.0 if terminal_execution is None else terminal_execution["cost_usd"],
            "post_cost_equity_usd": float(equity),
        },
        "estimated_cost_usd": float(cost_usd),
        "trade_count": int(trade_count),
        "rebalance_decision_count": int(rebalance_count),
        "peak_gross_exposure": peak_exposure["gross"],
        "peak_abs_net_exposure": peak_exposure["absolute_net"],
        "peak_single_asset_exposure": peak_exposure["single_asset"],
        "exposure_limit_violations": len(violations),
        "queued_reduction_count": len(queued_reductions),
        "overlay_events": events,
        "hard_risk_off_ending_state": bool(hard_risk_off),
        "equity_point_counts": phase_counts,
        "equity_points": equity_points,
        "post_cost_drawdown_points": post_cost_drawdown_points,
        "exposure_violations": violations,
        "queued_reductions": queued_reductions,
        "order_executions": order_executions,
    }


def build_report(timestamps, price, profile_center, profile_dispersion, trade_counts, tick_bar_counts):
    returns, direction, strength, edge_z, warmup = causal_signal(price, profile_center, profile_dispersion)
    boundaries = np.linspace(warmup, len(timestamps) - 1, 4, dtype=int)
    folds = []
    fold_results = []
    for index in range(3):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        fold = {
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
        }
        folds.append(fold)
        result = simulate(timestamps, price, returns, direction, strength, edge_z, start, end)
        result["fold"] = index + 1
        fold_results.append(result)

    positive = all(item["return"] > 0.0 for item in fold_results)
    worst_mdd = min(item["max_drawdown"] for item in fold_results)
    total_violations = sum(item["exposure_limit_violations"] for item in fold_results)
    mdd_pass = worst_mdd >= -0.20
    rails_pass = total_violations == 0
    accepted = positive and mdd_pass and rails_pass
    gate = {
        "rule": "all three net fold returns > 0; worst MDD >= -20%; zero exposure violations",
        "all_three_net_fold_returns_gt_zero": bool(positive),
        "worst_mdd_gte_negative_20_percent": bool(mdd_pass),
        "zero_exposure_violations": bool(rails_pass),
        "pass": bool(accepted),
    }
    conclusion = (
        "CORRECTED RESULT — ACCEPT: the single buffered defensive-rail configuration passed the exact predeclared gate."
        if accepted
        else "CORRECTED RESULT — REJECT: the single buffered defensive-rail configuration failed the exact predeclared gate; no alternative buffer was selected."
    )
    return {
        "experiment": "buffered defensive-rail replay",
        "predeclaration": "PROFILE_MOMENTUM_PROGRAM.md lines 196-204",
        "data": {
            "assets": list(ASSETS),
            "five_minute_bars": int(len(timestamps)),
            "raw_trade_counts": trade_counts,
            "completed_300_tick_bar_counts": tick_bar_counts,
            "timestamp_convention": "All bar, decision, fill, violation, and liquidation timestamps are explicit five-minute close timestamps.",
            "start": iso_timestamp(timestamps[0]),
            "end": iso_timestamp(timestamps[-1]),
        },
        "configuration": CONFIGURATION,
        "protocol": {
            "starting_equity_usd": STARTING_EQUITY_USD,
            "source": "Local BTC/ETH/SOL/HYPE raw trades; execution prices and marks are five-minute trade VWAPs timestamped at the close.",
            "profile_causality": "At a five-minute close, the profile uses exactly the latest 48 fully completed 300-trade bars whose final print is at or before that close.",
            "upstream_score": "Frozen corrected overlay_defensive score: 30% 48-bar momentum, 50% 288-bar momentum, and 20% displacement from the completed profile; spread gate 0.25 chooses one long and one short.",
            "edge": "Signals are built before payoff estimation. The first signal's outcome matures on the following close, and no edge is estimated until a complete 288-outcome strategy-payoff window exists. The frozen t-like estimate is clipped [-2,2] with edge gate -0.25 and nonnegative tilt 0.35.",
            "execution": "A decision at explicit five-minute close t executes at the next close's VWAP. Old dollar holdings own the complete move into that fill. Every dollar of one-way traded notional pays 10 bps.",
            "scheduled_targets": "Decisions occur on the fixed 576-bar clock and use 28.5% single-asset, 66.5% gross, and 28.5% absolute-net buffers. Same-sign increases are limited to 12 percentage points per decision.",
            "rail_response": "Every market-mark and post-cost state is checked against unchanged 30% single-asset, 70% gross, and 30% absolute-net rails. A breach remains a violation and queues only magnitude reductions for the next close; it cannot increase or reverse another leg. A pending reduction dominates a coincident scheduled decision.",
            "holdings": "The ledger carries cash and signed dollar holdings. Holdings mark with each asset's VWAP return and drift between trades; execution costs leave holdings unchanged, reduce cash/equity, and exposures are recomputed against post-cost equity without free target restoration.",
            "drawdown": "Every market mark and immediately post-cost point enters peak and MDD. Soft/hard thresholds are -6%/-12%; hard breach permanently queues next-close liquidation.",
            "folds": "The same three chronological folds are independently initialized from $100 cash and zero inventory. The fold-start close is recorded before its first decision, and each fold force-liquidates at the final close VWAP with charged turnover.",
            "recording": "equity_points contains every fold close from start through end plus every cost-bearing post-cost point, with cash, signed dollar holdings, weights, and equity. Violations, queued reductions, executions, and terminal liquidation are event-level records.",
            "model_selection": "Exactly one predeclared configuration is run once. Parameters and the pass/fail rule are not changed after fold outcomes.",
        },
        "folds": folds,
        "result": {
            "folds": fold_results,
            "mean_return": float(np.mean([item["return"] for item in fold_results])),
            "positive_folds": int(sum(item["return"] > 0.0 for item in fold_results)),
            "worst_fold_drawdown": float(worst_mdd),
            "total_exposure_limit_violations": int(total_violations),
            "total_queued_reductions": int(sum(item["queued_reduction_count"] for item in fold_results)),
            "pass_fail_gate": gate,
            "conclusion": conclusion,
        },
    }


def markdown(report):
    result = report["result"]
    config = report["configuration"]
    rails = config["acceptance_rails"]
    buffers = config["scheduled_target_buffers"]
    lines = [
        "# Buffered Defensive-Rail Replay",
        "",
        "## Predeclared single experiment",
        "",
        "This is exactly the next experiment declared in `PROFILE_MOMENTUM_PROGRAM.md` lines 196–204. It evaluates one fixed configuration, not a sweep, and does not select a different buffer after observing folds.",
        "",
        "- **Frozen alpha and profile:** corrected `overlay_defensive` upstream score; 48 fully completed 300-trade bars; the edge gate -0.25 and tilt 0.35 are applied only after all 288 causal signal-payoff outcomes have matured.",
        "- **Frozen sizing:** 24% annual volatility target, correlation strength 1.00, 12% inventory step, and -6%/-12% soft/hard drawdown thresholds with a 25% drawdown floor.",
        "- **Scheduled target buffers:** 28.5% single asset, 66.5% gross, and 28.5% absolute net on the fixed 576-bar decision clock.",
        "- **Unchanged acceptance rails:** 30% single asset, 70% gross, and 30% absolute net. Every market-mark and post-cost breach remains recorded. It queues only risk reduction for the next VWAP and never increases or reverses another leg.",
        "- **Execution/accounting:** every event uses an explicit five-minute close timestamp. Old dollar holdings own the move into each next-close VWAP. The ledger carries cash plus signed dollar holdings, which drift between trades; a 10 bps fee reduces cash/equity without silently shrinking holdings, and exposures are recomputed post-cost. Final-close liquidation is mandatory and charged.",
        "- **Complete ledger:** the JSON `result.folds[].equity_points` starts with the fold's $100 cash close and records every subsequent market mark and cost-bearing post-cost point, including cash, dollar holdings, weights, and equity. The same fold object records all violations, queued reductions, fills, post-cost drawdown points, and terminal liquidation.",
        "",
        "## Frozen configuration",
        "",
        "| Ann. vol | Profile | Schedule | Corr. | Edge gate / tilt | Inventory step | Soft / hard DD | Cost |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {config['annual_volatility_target']:.0%} | {PROFILE_BARS} × {TICK_BAR_TRADES} trades | {REBALANCE_BARS} bars | {config['correlation_strength']:.2f} | {config['edge_gate']:.2f} / {config['edge_tilt']:.2f} | {config['inventory_step']:.0%} | {config['drawdown_soft']:.0%} / {config['drawdown_hard']:.0%} | {config['one_way_cost_bps']:.0f} bps |",
        "",
        "| Limit | Acceptance rail | Scheduled target buffer |",
        "|---|---:|---:|",
        f"| Single asset | {rails['single_asset']:.1%} | {buffers['single_asset']:.1%} |",
        f"| Gross | {rails['gross']:.1%} | {buffers['gross']:.1%} |",
        f"| Absolute net | {rails['absolute_net']:.1%} | {buffers['absolute_net']:.1%} |",
        "",
        "## Corrected three chronological folds after all costs",
        "",
        "| Fold | Period UTC | Return | MDD | Turnover | Terminal turnover / cost | Total cost | Trades | Peak gross | Peak abs net | Peak asset | Violations | Queued reductions |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold, metrics in zip(report["folds"], result["folds"]):
        terminal = metrics["terminal_liquidation"]
        lines.append(
            f"| {fold['fold']} | {fold['start']} to {fold['end']} | {metrics['return']:.2%} | "
            f"{metrics['max_drawdown']:.2%} | {metrics['total_turnover']:.4f} | "
            f"{terminal['turnover']:.4f} / ${terminal['cost_usd']:.4f} | ${metrics['estimated_cost_usd']:.4f} | "
            f"{metrics['trade_count']} | {metrics['peak_gross_exposure']:.4f} | "
            f"{metrics['peak_abs_net_exposure']:.4f} | {metrics['peak_single_asset_exposure']:.4f} | "
            f"{metrics['exposure_limit_violations']} | {metrics['queued_reduction_count']} |"
        )

    lines += ["", "## Recorded rail violations", ""]
    if result["total_exposure_limit_violations"] == 0:
        lines.append("No market-mark or post-cost exposure violation occurred in any fold.")
    else:
        lines += [
            "Every violation follows; `Excess` is observed exposure minus the unchanged acceptance rail.",
            "",
            "| Fold | ID | Timestamp | Phase | Rail | Observed | Limit | Excess | Reduction queue |",
            "|---:|---:|---|---|---|---:|---:|---:|---:|",
        ]
        for metrics in result["folds"]:
            for violation in metrics["exposure_violations"]:
                for rail, breach in violation["breaches"].items():
                    lines.append(
                        f"| {metrics['fold']} | {violation['violation_id']} | {violation['timestamp']} | "
                        f"{violation['phase']} | {rail} | {breach['observed']:.8f} | {breach['rail']:.8f} | "
                        f"{breach['excess']:.8f} | {violation['queued_reduction_id']} |"
                    )

    lines += ["", "## Queued risk reductions", ""]
    if result["total_queued_reductions"] == 0:
        lines.append("No rail or hard-drawdown reduction was queued.")
    else:
        lines += [
            "| Fold | Queue | Kind | Queued at / phase | Scheduled fill | Status | Target gross | Target abs net | Target asset | Turnover | Cost |",
            "|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for metrics in result["folds"]:
            for queued in metrics["queued_reductions"]:
                target = queued["queued_target_exposure"]
                lines.append(
                    f"| {metrics['fold']} | {queued['queue_id']} | {queued['kind']} | "
                    f"{queued['queued_at']} / {queued['queued_phase']} | {queued['scheduled_fill']} | {queued['status']} | "
                    f"{target['gross']:.8f} | {target['absolute_net']:.8f} | {target['single_asset']:.8f} | "
                    f"{queued.get('turnover', 0.0):.8f} | ${queued.get('cost_usd', 0.0):.6f} |"
                )

    lines += ["", "## Post-cost drawdown points", ""]
    lines += [
        "| Fold | Timestamp | Order | Cost | Equity | Drawdown |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for metrics in result["folds"]:
        for point in metrics["post_cost_drawdown_points"]:
            lines.append(
                f"| {metrics['fold']} | {point['timestamp']} | {point['order_kind']} | "
                f"${point['cost_usd']:.6f} | ${point['equity_usd']:.6f} | {point['drawdown']:.6%} |"
            )

    gate = result["pass_fail_gate"]
    lines += [
        "",
        "## Exact pass/fail gate",
        "",
        "**Single gate:** all three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations. Any violation rejects the configuration even when corrected at the next VWAP.",
        "",
        f"- All three net returns > 0: **{'PASS' if gate['all_three_net_fold_returns_gt_zero'] else 'FAIL'}**",
        f"- Worst MDD ≥ -20% ({result['worst_fold_drawdown']:.2%}): **{'PASS' if gate['worst_mdd_gte_negative_20_percent'] else 'FAIL'}**",
        f"- Zero exposure violations ({result['total_exposure_limit_violations']} observed): **{'PASS' if gate['zero_exposure_violations'] else 'FAIL'}**",
        f"- **Overall: {'PASS' if gate['pass'] else 'FAIL'}**",
        "",
        result["conclusion"],
        "",
    ]
    return "\n".join(lines)


def main():
    data = load_market_data()
    report = build_report(*data)
    json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown_text = markdown(report)
    (HERE / "buffered_defensive_replay.json").write_text(json_text)
    (HERE / "BUFFERED_DEFENSIVE_REPLAY.md").write_text(markdown_text)
    print(json.dumps({
        "conclusion": report["result"]["conclusion"],
        "fold_returns": [item["return"] for item in report["result"]["folds"]],
        "worst_mdd": report["result"]["worst_fold_drawdown"],
        "exposure_violations": report["result"]["total_exposure_limit_violations"],
        "pass": report["result"]["pass_fail_gate"]["pass"],
    }, indent=2))


if __name__ == "__main__":
    main()
