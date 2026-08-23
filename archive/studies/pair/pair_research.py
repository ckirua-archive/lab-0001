"""Walk-forward BTC/HYPE relative-value research using stink-quoter Kraken data.

The data source supplies USD spot prices. The backtest models a dollar-neutral
long/short basket, so it is research only until a venue with borrow or perpetual
execution for both legs is selected.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STINK_QUOTER = _REPO_ROOT / "stink-quoter"
if str(_STINK_QUOTER) not in sys.path:
    sys.path.insert(0, str(_STINK_QUOTER))

from stink_quoter.data.kraken import load_ohlcvt  # noqa: E402


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    interval_minutes: int = 60
    lookback_bars: int = 24 * 7
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_hold_bars: int = 24 * 14
    cost_bps_per_leg: float = 20.0


@dataclass(frozen=True, slots=True)
class Trade:
    entry_ts: int
    exit_ts: int
    direction: int
    entry_z: float
    exit_z: float
    gross_return: float
    net_return: float
    exit_reason: str


def aligned_log_prices(interval_minutes: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return timestamps and aligned BTC/HYPE log-close prices from Kraken trades."""
    btc = load_ohlcvt("BTC", interval=interval_minutes, source="trades")
    hype = load_ohlcvt("HYPE", interval=interval_minutes, source="trades")
    common_ts, btc_idx, hype_idx = np.intersect1d(btc.ts, hype.ts, return_indices=True)
    if len(common_ts) == 0:
        raise RuntimeError("BTC and HYPE have no overlapping historical bars")
    return common_ts, np.log(btc.close[btc_idx]), np.log(hype.close[hype_idx])


def walk_forward_residuals(
    log_btc: np.ndarray, log_hype: np.ndarray, lookback_bars: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate beta and residual z-score strictly from bars before each signal."""
    if log_btc.shape != log_hype.shape:
        raise ValueError("log_btc and log_hype must have the same shape")
    if lookback_bars < 3:
        raise ValueError("lookback_bars must be at least 3")

    n = len(log_btc)
    beta = np.full(n, np.nan)
    residual = np.full(n, np.nan)
    zscore = np.full(n, np.nan)
    if n <= lookback_bars:
        return beta, residual, zscore

    # Prefix sums yield each prior-only OLS window in O(n), avoiding repeated
    # full-window regressions at intraday resolutions.
    x, y = log_btc, log_hype
    prefix = lambda values: np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    sum_x, sum_y = prefix(x), prefix(y)
    sum_xx, sum_yy, sum_xy = prefix(x * x), prefix(y * y), prefix(x * y)
    starts = np.arange(0, n - lookback_bars)
    ends = starts + lookback_bars
    sx, sy = sum_x[ends] - sum_x[starts], sum_y[ends] - sum_y[starts]
    sxx, syy, sxy = sum_xx[ends] - sum_xx[starts], sum_yy[ends] - sum_yy[starts], sum_xy[ends] - sum_xy[starts]
    mean_x, mean_y = sx / lookback_bars, sy / lookback_bars
    centered_xx = sxx - sx * mean_x
    centered_xy = sxy - sx * mean_y
    valid = centered_xx > 0.0
    fitted_beta = np.full(len(starts), np.nan)
    fitted_beta[valid] = centered_xy[valid] / centered_xx[valid]
    # OLS residuals are centered; SSE = Syy - beta * Sxy.
    sse = (syy - sy * mean_y) - fitted_beta * centered_xy
    fitted_std = np.sqrt(np.maximum(sse, 0.0) / (lookback_bars - 1))
    current = ends
    fitted_residual = y[current] - (mean_y + fitted_beta * (x[current] - mean_x))
    valid &= fitted_std > 0.0
    beta[current[valid]] = fitted_beta[valid]
    residual[current[valid]] = fitted_residual[valid]
    zscore[current[valid]] = fitted_residual[valid] / fitted_std[valid]
    return beta, residual, zscore


def backtest(
    timestamps: Sequence[int], log_btc: np.ndarray, log_hype: np.ndarray, config: BacktestConfig
) -> list[Trade]:
    """Trade next-bar closes from walk-forward z-score entries and exits.

    Direction +1 is long HYPE / short beta-adjusted BTC; -1 is the inverse.
    Each leg has half the gross exposure. Costs apply on entry and exit to both legs.
    """
    ts = np.asarray(timestamps)
    if not (len(ts) == len(log_btc) == len(log_hype)):
        raise ValueError("timestamps and price series must have equal length")
    beta, _, zscore = walk_forward_residuals(log_btc, log_hype, config.lookback_bars)
    trades: list[Trade] = []
    direction = 0
    pending_direction = 0
    pending_z = pending_beta = 0.0
    entry_i = 0
    entry_btc = entry_hype = entry_z = entry_beta = 0.0
    # Four fills × half-gross leg notional = two gross-notional fee units.
    fee = 2.0 * config.cost_bps_per_leg / 10_000.0

    for i in range(config.lookback_bars, len(ts)):
        z = zscore[i]
        if not np.isfinite(z) or not np.isfinite(beta[i]):
            continue
        if direction == 0:
            if pending_direction:
                direction = pending_direction
                pending_direction = 0
                entry_i = i
                entry_btc, entry_hype = log_btc[i], log_hype[i]
                entry_z, entry_beta = pending_z, pending_beta
                continue
            if z >= config.entry_z:
                pending_direction = -1
            elif z <= -config.entry_z:
                pending_direction = 1
            else:
                continue
            pending_z, pending_beta = float(z), float(beta[i])
            continue

        reason = ""
        if abs(z) <= config.exit_z:
            reason = "mean_reversion"
        elif abs(z) >= config.stop_z:
            reason = "z_stop"
        elif i - entry_i >= config.max_hold_bars:
            reason = "time_stop"
        if not reason:
            continue

        btc_return = float(np.exp(log_btc[i] - entry_btc) - 1.0)
        hype_return = float(np.exp(log_hype[i] - entry_hype) - 1.0)
        # Scale the BTC leg by the signal-time hedge ratio, then normalize dollar weights.
        btc_weight = abs(entry_beta)
        hype_weight = 1.0
        total_weight = btc_weight + hype_weight
        spread_return = direction * (hype_weight * hype_return - entry_beta * btc_return) / total_weight
        trades.append(
            Trade(
                entry_ts=int(ts[entry_i]), exit_ts=int(ts[i]), direction=direction,
                entry_z=entry_z, exit_z=float(z), gross_return=spread_return,
                net_return=spread_return - fee, exit_reason=reason,
            )
        )
        direction = 0
    if direction:
        i = len(ts) - 1
        btc_return = float(np.exp(log_btc[i] - entry_btc) - 1.0)
        hype_return = float(np.exp(log_hype[i] - entry_hype) - 1.0)
        total_weight = abs(entry_beta) + 1.0
        spread_return = direction * (hype_return - entry_beta * btc_return) / total_weight
        trades.append(
            Trade(
                entry_ts=int(ts[entry_i]), exit_ts=int(ts[i]), direction=direction,
                entry_z=entry_z, exit_z=float(zscore[i]), gross_return=spread_return,
                net_return=spread_return - fee, exit_reason="end_of_data",
            )
        )
    return trades


def summarize(trades: Sequence[Trade], config: BacktestConfig) -> dict[str, object]:
    net_returns = np.asarray([t.net_return for t in trades], dtype=float)
    gross_returns = np.asarray([t.gross_return for t in trades], dtype=float)
    cumulative = float(np.prod(1.0 + net_returns) - 1.0) if len(net_returns) else 0.0
    wins = int(np.count_nonzero(net_returns > 0.0))
    return {
        "config": asdict(config),
        "trade_count": len(trades),
        "win_rate": float(wins / len(trades)) if trades else None,
        "mean_gross_return": float(gross_returns.mean()) if trades else None,
        "mean_net_return": float(net_returns.mean()) if trades else None,
        "cumulative_net_return": cumulative,
        "exit_counts": {reason: sum(t.exit_reason == reason for t in trades) for reason in ("mean_reversion", "z_stop", "time_stop")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--lookback-bars", type=int, default=24 * 7)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--stop-z", type=float, default=4.0)
    parser.add_argument("--max-hold-bars", type=int, default=24 * 14)
    parser.add_argument("--cost-bps-per-leg", type=float, default=20.0)
    parser.add_argument("--trades-output", type=Path)
    args = parser.parse_args()
    config = BacktestConfig(args.interval, args.lookback_bars, args.entry_z, args.exit_z, args.stop_z, args.max_hold_bars, args.cost_bps_per_leg)
    timestamps, log_btc, log_hype = aligned_log_prices(config.interval_minutes)
    trades = backtest(timestamps, log_btc, log_hype, config)
    result = summarize(trades, config) | {"data": {"start_ts": int(timestamps[0]), "end_ts": int(timestamps[-1]), "bars": len(timestamps)}}
    if args.trades_output:
        args.trades_output.write_text(json.dumps([asdict(t) for t in trades], indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
