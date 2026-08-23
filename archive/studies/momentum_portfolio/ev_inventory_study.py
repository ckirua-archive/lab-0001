#!/usr/bin/env python3
"""Causal EV, volatility, and inventory sizing on a fixed trend/profile signal."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from raw_vwap_model import ASSETS, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STINK_ROOT = ROOT / "stink-quoter"
if str(STINK_ROOT) not in sys.path:
    sys.path.insert(0, str(STINK_ROOT))

from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import build_volume_profile

STARTING_EQUITY_USD = 100.0
COST_BPS_PER_UNIT_TURNOVER = 10.0
COST_RATE = COST_BPS_PER_UNIT_TURNOVER / 10_000.0
REBALANCE_BARS = 96
MOMENTUM_HORIZONS = (96, 288, 864)
VOLATILITY_WINDOW = 288
PROFILE_TICKS = 300
PROFILE_LOOKBACK = 48
PROFILE_BIN_BPS = 8.0
PROFILE_MAX_DISTANCE_BPS = 50.0
GROSS_CAP = 0.80
NET_CAP = 0.60
ASSET_CAP = 0.35
INVENTORY_BUFFER = 0.10
TARGET_FIVE_MINUTE_VOL = 0.0012
EV_DECAY = 0.94
EV_PRIOR_OBSERVATIONS = 20.0
EV_CLIP = 0.0100
METHODS = ("equal_weight", "inverse_volatility", "volatility_targeted", "shrinkage_ev_risk")
WARMUP = max(MOMENTUM_HORIZONS[-1], VOLATILITY_WINDOW, REBALANCE_BARS) + 1


def iso_timestamp(timestamp: int) -> str:
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def rolling_volatility(price: np.ndarray) -> np.ndarray:
    log_return = np.diff(np.log(price), axis=0)
    out = np.full_like(price, np.nan, dtype=float)
    for row in range(VOLATILITY_WINDOW, len(log_return) + 1):
        out[row] = np.std(log_return[row - VOLATILITY_WINDOW : row], axis=0, ddof=0)
    return out


def load_profile_bars() -> list:
    """Load each asset's raw prints once and form completed 300-print bars."""
    return [build_tick_bars(load_trades(asset, source="local", limit=None), PROFILE_TICKS) for asset in ASSETS]


class FixedSignal:
    """Fixed cross-sectional multi-horizon trend confirmed by a completed-tick POC."""

    def __init__(self, timestamps: np.ndarray, price: np.ndarray, info_bars: list):
        self.timestamps = timestamps
        self.price = price
        self.log_price = np.log(price)
        self.volatility = rolling_volatility(price)
        self.info_bars = info_bars
        self.profile_cache: dict[tuple[int, int], tuple[float, int]] = {}
        self.signal_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def profile_poc(self, asset: int, row: int) -> tuple[float, int]:
        key = (asset, row)
        if key in self.profile_cache:
            return self.profile_cache[key]
        info = self.info_bars[asset]
        # timestamps[row] names the five-minute bucket start. The decision occurs
        # after its close, so only tick bars ending no later than +300 seconds qualify.
        completed = int(np.searchsorted(info.end_ts, self.timestamps[row] + 300.0, side="right"))
        start = completed - PROFILE_LOOKBACK
        if start < 0:
            result = (float("nan"), completed)
        else:
            typical = info.typical[start:completed]
            volume = info.volume[start:completed]
            reference = float(np.median(typical))
            profile = build_volume_profile(
                typical,
                volume,
                bin_size=max(reference * PROFILE_BIN_BPS * 1e-4, 1e-8),
                top_hvn=3,
            )
            if not profile.hvn_idx.size:
                result = (float("nan"), completed)
            else:
                strongest = int(profile.hvn_idx[np.argmax(profile.volume[profile.hvn_idx])])
                result = (float(profile.bin_centers[strongest]), completed)
        self.profile_cache[key] = result
        return result

    def at(self, row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if row in self.signal_cache:
            return self.signal_cache[row]
        changes = np.stack([self.log_price[row] - self.log_price[row - horizon] for horizon in MOMENTUM_HORIZONS])
        scale = np.maximum(
            self.volatility[row] * np.sqrt(np.asarray(MOMENTUM_HORIZONS))[:, None],
            1e-12,
        )
        normalized = changes / scale
        trend_score = np.mean(normalized, axis=0)
        # Fixed asymmetric persistence rule: rebounds need 8h+24h agreement,
        # while shorts require the slower 24h+72h downtrend to agree.
        candidate = np.where(
            (changes[0] > 0.0) & (changes[1] > 0.0),
            1.0,
            np.where((changes[1] < 0.0) & (changes[2] < 0.0), -1.0, 0.0),
        )
        profile_allowed = np.zeros(len(ASSETS), dtype=bool)
        completed_counts = np.zeros(len(ASSETS), dtype=float)
        for asset in range(len(ASSETS)):
            poc, completed = self.profile_poc(asset, row)
            completed_counts[asset] = completed
            if np.isfinite(poc):
                displacement_bps = abs(self.price[row, asset] / poc - 1.0) * 10_000.0
                profile_allowed[asset] = displacement_bps <= PROFILE_MAX_DISTANCE_BPS
        candidate = np.where(profile_allowed, candidate, 0.0)
        # The base signal selects at most the strongest long and strongest short.
        # Every sizing method receives exactly this direction vector.
        direction = np.zeros(len(ASSETS), dtype=float)
        longs = np.flatnonzero(candidate > 0.0)
        shorts = np.flatnonzero(candidate < 0.0)
        if longs.size:
            direction[longs[int(np.argmax(trend_score[longs]))]] = 1.0
        if shorts.size:
            direction[shorts[int(np.argmin(trend_score[shorts]))]] = -1.0
        strength = np.clip(np.abs(trend_score), 0.0, 3.0) / 3.0
        result = (direction, strength, completed_counts)
        self.signal_cache[row] = result
        return result


def exposure_project(weights: np.ndarray) -> np.ndarray:
    """Project magnitudes onto explicit rails without changing any sign."""
    projected = np.clip(weights, -ASSET_CAP, ASSET_CAP)
    gross = float(np.abs(projected).sum())
    if gross > GROSS_CAP:
        projected *= GROSS_CAP / gross
    net = float(projected.sum())
    if abs(net) > NET_CAP:
        projected *= NET_CAP / abs(net)
    return projected


def inventory_aware_order(current: np.ndarray, desired: np.ndarray) -> tuple[np.ndarray, int]:
    """Taper only risk-increasing orders inside the per-asset cap buffer."""
    desired = exposure_project(desired)
    target = desired.copy()
    suppressed = 0
    for asset in range(len(current)):
        delta = desired[asset] - current[asset]
        increasing = (
            current[asset] * desired[asset] >= 0.0
            and np.sign(delta) == np.sign(current[asset])
            and abs(desired[asset]) > abs(current[asset])
        )
        if increasing and abs(current[asset]) > ASSET_CAP - INVENTORY_BUFFER:
            factor = max(0.0, (ASSET_CAP - abs(current[asset])) / INVENTORY_BUFFER)
            if factor < 1.0:
                target[asset] = current[asset] + factor * delta
                suppressed += 1
    return exposure_project(target), suppressed


def desired_weights(method: str, direction: np.ndarray, strength: np.ndarray, volatility: np.ndarray, ev: np.ndarray) -> np.ndarray:
    active = direction != 0.0
    if not np.any(active):
        return np.zeros(len(direction), dtype=float)
    safe_vol = np.maximum(volatility, 1e-6)
    if method == "equal_weight":
        magnitude = active.astype(float)
        scale = GROSS_CAP / magnitude.sum()
    elif method == "inverse_volatility":
        magnitude = active / safe_vol
        scale = GROSS_CAP / magnitude.sum()
    elif method == "volatility_targeted":
        magnitude = active / safe_vol
        unit = magnitude / magnitude.sum()
        forecast_vol = float(np.sqrt(np.sum((unit * safe_vol) ** 2)))
        scale = min(GROSS_CAP, TARGET_FIVE_MINUTE_VOL / max(forecast_vol, 1e-12))
        magnitude = unit
    elif method == "shrinkage_ev_risk":
        positive_edge = np.maximum(ev, 0.0)
        magnitude = active * strength * positive_edge / (safe_vol * safe_vol)
        if magnitude.sum() <= 0.0:
            return np.zeros(len(direction), dtype=float)
        confidence = min(1.0, float(np.max(positive_edge)) / 0.0030)
        scale = GROSS_CAP * confidence / magnitude.sum()
    else:
        raise ValueError(method)
    return exposure_project(direction * magnitude * scale)


def seed_ev(signal: FixedSignal, start: int) -> tuple[np.ndarray, np.ndarray]:
    numerator = np.zeros(len(ASSETS), dtype=float)
    mass = np.zeros(len(ASSETS), dtype=float)
    for row in range(WARMUP, start - REBALANCE_BARS, REBALANCE_BARS):
        direction, _, _ = signal.at(row)
        outcome = direction * (signal.price[row + REBALANCE_BARS + 1] / signal.price[row + 1] - 1.0)
        observed = direction != 0.0
        numerator[observed] = EV_DECAY * numerator[observed] + (1.0 - EV_DECAY) * outcome[observed]
        mass[observed] = EV_DECAY * mass[observed] + (1.0 - EV_DECAY)
    return numerator, mass


def shrunk_ev(numerator: np.ndarray, mass: np.ndarray) -> np.ndarray:
    raw = np.divide(numerator, mass, out=np.zeros_like(numerator), where=mass > 0.0)
    effective = mass / (1.0 - EV_DECAY)
    shrink = effective / (effective + EV_PRIOR_OBSERVATIONS)
    return np.clip(raw, -EV_CLIP, EV_CLIP) * shrink


def simulate_fold(signal: FixedSignal, start: int, end: int, method: str) -> dict:
    positions = np.zeros(len(ASSETS), dtype=float)
    cash = STARTING_EQUITY_USD
    equity = STARTING_EQUITY_USD
    curve = [equity]
    turnover = cost_usd = 0.0
    peak_gross = peak_net = peak_asset = 0.0
    violations = suppressed_orders = rebalances = 0
    calibration: list[tuple[float, float]] = []
    numerator, mass = seed_ev(signal, start)
    prior_row = None
    prior_direction = None

    for decision in range(start, end - 1, REBALANCE_BARS):
        execution = decision + 1
        next_execution = min(decision + REBALANCE_BARS + 1, end)
        if prior_row is not None:
            observed = prior_direction != 0.0
            outcome = prior_direction * (signal.price[execution] / signal.price[prior_row + 1] - 1.0)
            numerator[observed] = EV_DECAY * numerator[observed] + (1.0 - EV_DECAY) * outcome[observed]
            mass[observed] = EV_DECAY * mass[observed] + (1.0 - EV_DECAY)
        direction, strength, _ = signal.at(decision)
        forecast = shrunk_ev(numerator, mass)
        desired = desired_weights(method, direction, strength, signal.volatility[decision], forecast)

        current = positions / equity
        target, suppressed = inventory_aware_order(current, desired)
        trade_turnover = float(np.abs(target - current).sum())
        trade_cost = equity * COST_RATE * trade_turnover
        equity -= trade_cost
        turnover += trade_turnover
        cost_usd += trade_cost
        positions = target * equity
        cash = equity - float(positions.sum())
        curve.append(equity)
        suppressed_orders += suppressed
        rebalances += 1

        gross, net, asset_max = float(np.abs(target).sum()), float(abs(target.sum())), float(np.max(np.abs(target)))
        peak_gross, peak_net, peak_asset = max(peak_gross, gross), max(peak_net, net), max(peak_asset, asset_max)
        violations += int(gross > GROSS_CAP + 1e-10 or net > NET_CAP + 1e-10 or asset_max > ASSET_CAP + 1e-10)

        for row in range(execution + 1, next_execution + 1):
            positions *= signal.price[row] / signal.price[row - 1]
            equity = cash + float(positions.sum())
            curve.append(equity)
            weights = positions / equity
            gross = float(np.abs(weights).sum())
            net = float(abs(weights.sum()))
            asset_max = float(np.max(np.abs(weights)))
            peak_gross, peak_net, peak_asset = max(peak_gross, gross), max(peak_net, net), max(peak_asset, asset_max)
            violations += int(gross > GROSS_CAP + 1e-10 or net > NET_CAP + 1e-10 or asset_max > ASSET_CAP + 1e-10)

        holding_return = signal.price[next_execution] / signal.price[execution] - 1.0
        realized_signal = direction * holding_return
        calibration.extend((float(forecast[a]), float(realized_signal[a])) for a in range(len(ASSETS)) if direction[a] != 0.0)
        prior_row, prior_direction = decision, direction

    closing_weights = positions / equity
    closing_turnover = float(np.abs(closing_weights).sum())
    closing_cost = equity * COST_RATE * closing_turnover
    equity -= closing_cost
    turnover += closing_turnover
    cost_usd += closing_cost
    positions.fill(0.0)
    cash = equity
    curve.append(equity)
    values = np.asarray(curve)
    drawdown = values / np.maximum.accumulate(values) - 1.0
    forecast_values = np.asarray([x[0] for x in calibration], dtype=float)
    realized_values = np.asarray([x[1] for x in calibration], dtype=float)
    if len(calibration) >= 2 and np.std(forecast_values) > 0 and np.std(realized_values) > 0:
        correlation = float(np.corrcoef(forecast_values, realized_values)[0, 1])
    else:
        correlation = None
    return {
        "return": float(equity / STARTING_EQUITY_USD - 1.0),
        "ending_equity_usd": float(equity),
        "max_drawdown": float(drawdown.min()),
        "total_turnover": float(turnover),
        "cost_usd": float(cost_usd),
        "rebalances": int(rebalances),
        "inventory_suppressed_orders": int(suppressed_orders),
        "peak_gross_exposure": float(peak_gross),
        "peak_net_exposure": float(peak_net),
        "peak_asset_exposure": float(peak_asset),
        "exposure_limit_violations": int(violations),
        "calibration": {
            "observations": int(len(calibration)),
            "mean_forecast_ev": float(forecast_values.mean()) if len(calibration) else None,
            "mean_realized_signal_return": float(realized_values.mean()) if len(calibration) else None,
            "forecast_realized_correlation": correlation,
        },
    }


def calibration_summary(folds: list[dict]) -> dict:
    observations = sum(fold["calibration"]["observations"] for fold in folds)
    forecast = [fold["calibration"]["mean_forecast_ev"] for fold in folds if fold["calibration"]["mean_forecast_ev"] is not None]
    realized = [fold["calibration"]["mean_realized_signal_return"] for fold in folds if fold["calibration"]["mean_realized_signal_return"] is not None]
    correlations = [fold["calibration"]["forecast_realized_correlation"] for fold in folds if fold["calibration"]["forecast_realized_correlation"] is not None]
    return {
        "observations": int(observations),
        "mean_fold_forecast_ev": float(np.mean(forecast)) if forecast else None,
        "mean_fold_realized_signal_return": float(np.mean(realized)) if realized else None,
        "mean_fold_forecast_realized_correlation": float(np.mean(correlations)) if correlations else None,
    }


def build_report() -> dict:
    timestamps, price, _, _ = load()
    signal = FixedSignal(timestamps, price, load_profile_bars())
    boundaries = np.linspace(WARMUP, len(timestamps) - 1, 4, dtype=int)
    folds = []
    for index in range(3):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        folds.append({
            "fold": index + 1,
            "start_index": start,
            "end_index": end,
            "start": iso_timestamp(timestamps[start]),
            "end": iso_timestamp(timestamps[end]),
        })
    results = []
    for method in METHODS:
        fold_results = [simulate_fold(signal, fold["start_index"], fold["end_index"], method) for fold in folds]
        returns = np.asarray([fold["return"] for fold in fold_results])
        drawdowns = np.asarray([fold["max_drawdown"] for fold in fold_results])
        violations = sum(fold["exposure_limit_violations"] for fold in fold_results)
        accepted = bool(np.all(returns > 0.0) and np.min(drawdowns) >= -0.20 and violations == 0)
        results.append({
            "method": method,
            "folds": fold_results,
            "mean_return": float(returns.mean()),
            "fold_return_std": float(returns.std(ddof=0)),
            "positive_folds": int(np.sum(returns > 0.0)),
            "worst_fold_drawdown": float(drawdowns.min()),
            "total_turnover": float(sum(fold["total_turnover"] for fold in fold_results)),
            "peak_gross_exposure": float(max(fold["peak_gross_exposure"] for fold in fold_results)),
            "inventory_suppressed_orders": int(sum(fold["inventory_suppressed_orders"] for fold in fold_results)),
            "exposure_limit_violations": int(violations),
            "calibration": calibration_summary(fold_results),
            "accept": accepted,
        })
    equal = results[0]
    for result in results:
        result["stability_vs_equal_weight"] = {
            "fold_return_std_change": float(result["fold_return_std"] - equal["fold_return_std"]),
            "worst_drawdown_change": float(result["worst_fold_drawdown"] - equal["worst_fold_drawdown"]),
            "improves_stability": bool(result["fold_return_std"] < equal["fold_return_std"] and result["worst_fold_drawdown"] >= equal["worst_fold_drawdown"]),
        }
    accepted_names = [result["method"] for result in results if result["accept"]]
    conclusion = (
        "ACCEPT: " + ", ".join(accepted_names) + " passed every net chronological fold, drawdown, and exposure rail."
        if accepted_names
        else "REJECT: no sizing method passed every net chronological fold, drawdown, and exposure rail."
    )
    return {
        "data": {
            "assets": list(ASSETS),
            "bars": int(len(timestamps)),
            "start": iso_timestamp(timestamps[0]),
            "end": iso_timestamp(timestamps[-1]),
        },
        "protocol": {
            "starting_equity_usd": STARTING_EQUITY_USD,
            "signal": "Fixed multi-timeframe cross-sectional trend: longs require 8h+24h positive momentum, shorts require persistent 24h+72h negative momentum, price must be within 50 bps of a completed-profile POC, and at most the strongest long and strongest short are retained; targets refresh every eight hours.",
            "profile": {"ticks_per_bar": PROFILE_TICKS, "lookback_completed_bars": PROFILE_LOOKBACK, "bin_bps": PROFILE_BIN_BPS, "maximum_poc_distance_bps": PROFILE_MAX_DISTANCE_BPS},
            "timing": "A decision after five-minute bar t executes at bar t+1 VWAP and earns returns only from that execution onward; there is no same-bar fill. Targets trade only every eight hours. Dollar holdings then compound with each asset return and weights drift naturally until the next scheduled trade. Equity and exposure are recorded bar by bar and immediately after every cost deduction. Each fold starts from cash and ends with a charged liquidation to cash.",
            "cost": {"bps_per_unit_one_way_turnover": COST_BPS_PER_UNIT_TURNOVER},
            "exposure_caps": {"gross": GROSS_CAP, "net_absolute": NET_CAP, "per_asset_absolute": ASSET_CAP, "hidden_leverage": False},
            "inventory": "Risk-reducing and direction-flip orders are not suppressed. Same-direction risk-increasing orders are linearly tapered inside the final 10% per-asset cap buffer.",
            "ev": {"source": "prior signal outcomes, whether traded or not", "decay": EV_DECAY, "prior_observations": EV_PRIOR_OBSERVATIONS, "clip_per_rebalance": EV_CLIP, "formula": "EV_hat=clip(EWMA(s*r), +/-0.010)*n_eff/(n_eff+20); size=max(EV_hat,0)*strength/sigma^2"},
            "sizing_formulae": {
                "equal_weight": "raw magnitude=1 for every nonzero fixed direction",
                "inverse_volatility": "raw magnitude=1/sigma_i",
                "volatility_targeted": "inverse-volatility mix scaled so diagonal five-minute portfolio volatility <=0.0012 and gross <=0.80",
                "shrinkage_ev_risk": "raw magnitude=max(EV_hat_i,0)*trend_strength_i/sigma_i^2; confidence scales gross but never changes signal sign",
            },
            "folds": "Three chronological contiguous folds after warmup; portfolio equity and inventory reset to $100 cash in each fold. EV seeding uses only signal outcomes strictly before that fold. Terminal holdings are liquidated at the fold-end VWAP and the liquidation turnover and cost are included.",
            "acceptance": "All three net returns >0, worst fold maximum drawdown >=-20%, and zero exposure-limit violations.",
        },
        "folds": folds,
        "results": results,
        "conclusion": conclusion,
    }


def markdown(report: dict) -> str:
    lines = [
        "# EV and Inventory Portfolio Sizing Study",
        "",
        "## Fixed Causal Protocol",
        f"- **Capital and rails:** ${report['protocol']['starting_equity_usd']:.0f} starting equity; gross <= {GROSS_CAP:.0%}, |net| <= {NET_CAP:.0%}, and |asset| <= {ASSET_CAP:.0%}. There is no hidden leverage.",
        "- **Signal:** longs require 8h+24h positive momentum; shorts require persistent 24h+72h negative momentum. Price must be within 50 bps of the POC from the latest 48 fully completed 300-print bars; the strongest long and strongest short are retained every eight hours. Sizing can suppress a direction to cash but never reverse it.",
        "- **Execution/accounting:** a completed five-minute bar decides and executes only at the next bar VWAP, so there is no same-bar fill. Target weights trade only on the eight-hour schedule. Between trades, dollar holdings compound asset by asset and portfolio weights drift without free rebalancing. Equity and exposure are sampled on every five-minute bar and again immediately after each cost, so drawdown includes every rebalance cost. Terminal holdings are liquidated at the fold-end VWAP, charged 10 bps per unit of one-way turnover, and each fold therefore begins and ends in cash.",
        "- **Inventory behavior:** reductions and direction flips pass; same-direction risk-increasing orders taper only inside the last 10% of the per-asset rail.",
        "",
        "## Sizing Formulae",
        "Let fixed signal $s_i\\in\\{-1,0,1\\}$ and trailing five-minute volatility be $\\sigma_i$. Equal weight uses $|w_i|\\propto1$; inverse volatility uses $|w_i|\\propto1/\\sigma_i$. Volatility targeting scales the inverse-volatility mix to $\\hat\\sigma_p\\le0.12\\%$ per five minutes, subject to all rails.",
        "",
        "The causal EV forecast uses prior fixed-signal outcomes (including untraded observations): $\\hat e_i=\\operatorname{clip}(\\operatorname{EWMA}(s_i r_i),\\pm100\\text{ bps})\\,n_{eff}/(n_{eff}+20)$. EV/risk magnitude is $|w_i|\\propto\\max(\\hat e_i,0)\\,q_i/\\sigma_i^2$, where $q_i$ is bounded trend strength. Negative EV may set size to zero; it cannot flip $s_i$.",
        "",
        "## Net Fold Results",
        "| sizing | fold returns | worst MDD | turnover | peak gross | violations | fold return std | stable vs equal | decision |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for result in report["results"]:
        fold_returns = " / ".join(f"{fold['return']:+.2%}" for fold in result["folds"])
        lines.append(
            f"| {result['method']} | {fold_returns} | {result['worst_fold_drawdown']:.2%} | {result['total_turnover']:.2f} | {result['peak_gross_exposure']:.2%} | {result['exposure_limit_violations']} | {result['fold_return_std']:.2%} | {'yes' if result['stability_vs_equal_weight']['improves_stability'] else 'no'} | {'ACCEPT' if result['accept'] else 'REJECT'} |"
        )
    lines.extend(["", "## EV Calibration", "| sizing | observations | mean forecast | mean realized signal outcome | mean fold correlation |", "|---|---:|---:|---:|---:|"])
    for result in report["results"]:
        calibration = result["calibration"]
        correlation = calibration["mean_fold_forecast_realized_correlation"]
        lines.append(
            f"| {result['method']} | {calibration['observations']} | {calibration['mean_fold_forecast_ev']:+.4%} | {calibration['mean_fold_realized_signal_return']:+.4%} | {correlation:+.3f} |"
        )
    improved = [result["method"] for result in report["results"][1:] if result["stability_vs_equal_weight"]["improves_stability"]]
    lines.extend([
        "",
        "## Decision",
        f"**{report['conclusion']}**",
        "",
        ("Net fold stability (lower fold-return standard deviation without a worse worst-fold drawdown) improves versus equal weight for: " + ", ".join(improved) + ".") if improved else "No alternative meets the predeclared two-part stability improvement test versus equal weight.",
        "",
        "Calibration is diagnostic rather than a claim of predictive significance: forecasts are clipped, strongly shrunk toward zero, and updated strictly after the corresponding outcome becomes observable.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    report = build_report()
    (HERE / "ev_inventory_study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (HERE / "EV_INVENTORY_STUDY.md").write_text(markdown(report))
    print(json.dumps({"conclusion": report["conclusion"], "methods": [{"method": r["method"], "returns": [f["return"] for f in r["folds"]], "accept": r["accept"]} for r in report["results"]]}, indent=2))


if __name__ == "__main__":
    main()
