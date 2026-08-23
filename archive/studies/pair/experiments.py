"""Leakage-safe BTC/HYPE pair-strategy experiment grid."""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pair_research import BacktestConfig, aligned_log_prices, backtest

COST_SCENARIOS_BPS = (10.0, 20.0, 30.0)
LOOKBACK_HOURS = (72, 168, 336)
ENTRY_Z = (1.5, 2.0, 2.5)
EXIT_Z = (0.25, 0.5)
STOP_Z = (3.5, 4.5)
MAX_HOLD_HOURS = 336


def metrics(trades) -> dict[str, float | int | None]:
    returns = np.asarray([trade.net_return for trade in trades], dtype=float)
    if not len(returns):
        return {"trades": 0, "net_cumulative_return": 0.0, "net_mean_return": None, "max_drawdown": 0.0}
    equity = np.cumprod(1.0 + returns)
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    return {
        "trades": len(trades),
        "net_cumulative_return": float(equity[-1] - 1.0),
        "net_mean_return": float(returns.mean()),
        "max_drawdown": float(drawdown.min()),
    }


def split_trades(trades, split_ts: int):
    """Exclude trades crossing the split; no outcome spans selection and holdout."""
    training = [trade for trade in trades if trade.exit_ts < split_ts]
    holdout = [trade for trade in trades if trade.entry_ts >= split_ts]
    return training, holdout


def with_execution_cost(trades, cost_bps_per_leg: float):
    """Apply four half-notional fills as two gross-notional fee units."""
    fee = 2.0 * cost_bps_per_leg / 10_000.0
    return [replace(trade, net_return=trade.gross_return - fee) for trade in trades]


def run_grid(
    timestamps: np.ndarray, log_btc: np.ndarray, log_hype: np.ndarray, interval_minutes: int
) -> dict[str, object]:
    if 60 % interval_minutes:
        raise ValueError("interval_minutes must divide one hour")
    bars_per_hour = 60 // interval_minutes
    lookbacks = tuple(hours * bars_per_hour for hours in LOOKBACK_HOURS)
    max_hold_bars = MAX_HOLD_HOURS * bars_per_hour
    split_index = len(timestamps) * 2 // 3
    split_ts = int(timestamps[split_index])
    rows: list[dict[str, object]] = []
    for lookback, entry, exit_, stop in itertools.product(lookbacks, ENTRY_Z, EXIT_Z, STOP_Z):
        base_config = BacktestConfig(
            interval_minutes=interval_minutes, lookback_bars=lookback, entry_z=entry,
            exit_z=exit_, stop_z=stop, max_hold_bars=max_hold_bars, cost_bps_per_leg=0.0,
        )
        gross_trades = backtest(timestamps, log_btc, log_hype, base_config)
        for cost in COST_SCENARIOS_BPS:
            config = replace(base_config, cost_bps_per_leg=cost)
            trades = with_execution_cost(gross_trades, cost)
            training, holdout = split_trades(trades, split_ts)
            rows.append({
                "config": asdict(config),
                "full": metrics(trades),
                "training": metrics(training),
                "holdout": metrics(holdout),
            })

    selections: dict[str, dict[str, object] | None] = {}
    for cost in COST_SCENARIOS_BPS:
        eligible = [
            row for row in rows
            if row["config"]["cost_bps_per_leg"] == cost and row["training"]["trades"] >= 3
        ]
        selections[str(cost)] = max(
            eligible,
            key=lambda row: (row["training"]["net_cumulative_return"], row["training"]["trades"]),
            default=None,
        )
    return {
        "protocol": {
            "signal": "walk-forward OLS residual z-score; execute at next bar close",
            "interval_minutes": interval_minutes,
            "lookback_hours": list(LOOKBACK_HOURS),
            "max_hold_hours": MAX_HOLD_HOURS,
            "split_index": split_index,
            "split_ts": split_ts,
            "selection": "highest training net cumulative return, requiring at least 3 closed trades",
            "crossing_trades": "excluded from both training and holdout",
            "cost_bps_per_leg": list(COST_SCENARIOS_BPS),
            "candidates": len(rows),
        },
        "rows": rows,
        "selected_by_cost": selections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=60, help="bar interval in minutes; must divide 60")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"btc_hype_{args.interval}m_experiments.json")
    timestamps, log_btc, log_hype = aligned_log_prices(args.interval)
    result = run_grid(timestamps, log_btc, log_hype, args.interval)
    result["data"] = {"bars": len(timestamps), "start_ts": int(timestamps[0]), "end_ts": int(timestamps[-1])}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(output), "data": result["data"], "selected_by_cost": result["selected_by_cost"]}, indent=2))


if __name__ == "__main__":
    main()
