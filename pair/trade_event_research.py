"""Event-time BTC/HYPE pair simulation using raw Kraken trade prints.

Signals are evaluated on HYPE trade events with the latest preceding BTC print.
A buy fills at the next buyer-initiated trade and a sell fills at the next
seller-initiated trade after the signal. This is a trade-print execution proxy,
not an order-book or queue-position simulator.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STINK_QUOTER = _REPO_ROOT / "stink-quoter"
if str(_STINK_QUOTER) not in sys.path:
    sys.path.insert(0, str(_STINK_QUOTER))

from stink_quoter.data.kraken import Trades, load_trades  # noqa: E402


@dataclass(frozen=True, slots=True)
class EventConfig:
    lookback_seconds: int = 7 * 86_400
    min_observations: int = 2_000
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_hold_seconds: int = 14 * 86_400
    cost_bps_per_leg: float = 20.0


@dataclass(frozen=True, slots=True)
class EventTrade:
    signal_ts: float
    entry_ts: float
    exit_ts: float
    direction: int
    beta: float
    entry_z: float
    exit_z: float
    btc_entry: float
    btc_exit: float
    hype_entry: float
    hype_exit: float
    gross_return: float
    net_return: float
    exit_reason: str


def prior_tick_prices(reference_ts: np.ndarray, ticks: Trades) -> np.ndarray:
    """Price of the most recent tick at or before every reference timestamp."""
    index = np.searchsorted(ticks.ts, reference_ts, side="right") - 1
    out = np.full(len(reference_ts), np.nan)
    valid = index >= 0
    out[valid] = ticks.price[index[valid]]
    return out


def time_window_zscores(
    ts: np.ndarray, log_btc: np.ndarray, log_hype: np.ndarray, config: EventConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Prior-only OLS residual z-scores over a wall-clock lookback window."""
    starts = np.searchsorted(ts, ts - config.lookback_seconds, side="left")
    ends = np.arange(len(ts))
    counts = ends - starts
    prefix = lambda values: np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    sx, sy = prefix(log_btc), prefix(log_hype)
    sxx, syy, sxy = prefix(log_btc * log_btc), prefix(log_hype * log_hype), prefix(log_btc * log_hype)
    n = counts.astype(float)
    sum_x, sum_y = sx[ends] - sx[starts], sy[ends] - sy[starts]
    sum_xx, sum_yy, sum_xy = sxx[ends] - sxx[starts], syy[ends] - syy[starts], sxy[ends] - sxy[starts]
    mean_x, mean_y = sum_x / np.maximum(n, 1.0), sum_y / np.maximum(n, 1.0)
    centered_xx = sum_xx - sum_x * mean_x
    centered_xy = sum_xy - sum_x * mean_y
    beta = np.full(len(ts), np.nan)
    valid = (counts >= config.min_observations) & (centered_xx > 0.0)
    beta[valid] = centered_xy[valid] / centered_xx[valid]
    sse = (sum_yy - sum_y * mean_y) - beta * centered_xy
    std = np.sqrt(np.maximum(sse, 0.0) / np.maximum(n - 1.0, 1.0))
    residual = log_hype - (mean_y + beta * (log_btc - mean_x))
    valid &= std > 0.0
    zscore = np.full(len(ts), np.nan)
    zscore[valid] = residual[valid] / std[valid]
    return beta, zscore


def next_aggressor_fill(ticks: Trades, side: str, after_ts: float) -> tuple[float, float] | None:
    mask = ticks.side == side
    ts, price = ticks.ts[mask], ticks.price[mask]
    index = np.searchsorted(ts, after_ts, side="right")
    if index == len(ts):
        return None
    return float(ts[index]), float(price[index])


def simulate(
    btc: Trades,
    hype: Trades,
    config: EventConfig,
    *,
    long_allowed: np.ndarray | None = None,
    short_allowed: np.ndarray | None = None,
) -> list[EventTrade]:
    """Simulate pair fills from raw aggressor-side trades, one position at a time."""
    if long_allowed is not None and long_allowed.shape != hype.ts.shape:
        raise ValueError("long_allowed must align with HYPE trades")
    if short_allowed is not None and short_allowed.shape != hype.ts.shape:
        raise ValueError("short_allowed must align with HYPE trades")
    btc_at_hype = prior_tick_prices(hype.ts, btc)
    valid = np.isfinite(btc_at_hype) & (hype.price > 0.0)
    ts, hype_price, btc_price = hype.ts[valid], hype.price[valid], btc_at_hype[valid]
    long_allowed = long_allowed[valid] if long_allowed is not None else None
    short_allowed = short_allowed[valid] if short_allowed is not None else None
    beta, zscore = time_window_zscores(ts, np.log(btc_price), np.log(hype_price), config)
    trades: list[EventTrade] = []
    i = 0
    fee = 2.0 * config.cost_bps_per_leg / 10_000.0
    while i < len(ts):
        z, hedge = zscore[i], beta[i]
        if not np.isfinite(z) or not np.isfinite(hedge) or abs(z) < config.entry_z:
            i += 1
            continue
        direction = -1 if z > 0.0 else 1
        if (direction == 1 and long_allowed is not None and not long_allowed[i]) or (
            direction == -1 and short_allowed is not None and not short_allowed[i]
        ):
            i += 1
            continue
        # Long leg buys at a subsequent buyer-initiated print; short leg sells at a subsequent seller print.
        hype_side, btc_side = ("b", "s") if direction == 1 else ("s", "b")
        hype_entry = next_aggressor_fill(hype, hype_side, float(ts[i]))
        btc_entry = next_aggressor_fill(btc, btc_side, float(ts[i]))
        if hype_entry is None or btc_entry is None:
            break
        entry_ts = max(hype_entry[0], btc_entry[0])
        i = int(np.searchsorted(ts, entry_ts, side="right"))
        while i < len(ts):
            exit_z = zscore[i]
            reason = ""
            if np.isfinite(exit_z) and abs(exit_z) <= config.exit_z:
                reason = "mean_reversion"
            elif np.isfinite(exit_z) and abs(exit_z) >= config.stop_z:
                reason = "z_stop"
            elif ts[i] - entry_ts >= config.max_hold_seconds:
                reason = "time_stop"
            if not reason:
                i += 1
                continue
            hype_exit = next_aggressor_fill(hype, "s" if direction == 1 else "b", float(ts[i]))
            btc_exit = next_aggressor_fill(btc, "b" if direction == 1 else "s", float(ts[i]))
            if hype_exit is None or btc_exit is None:
                return trades
            exit_ts = max(hype_exit[0], btc_exit[0])
            btc_return = btc_exit[1] / btc_entry[1] - 1.0
            hype_return = hype_exit[1] / hype_entry[1] - 1.0
            gross = direction * (hype_return - hedge * btc_return) / (1.0 + abs(hedge))
            trades.append(EventTrade(float(ts[i]), entry_ts, exit_ts, direction, float(hedge), float(z), float(exit_z), btc_entry[1], btc_exit[1], hype_entry[1], hype_exit[1], gross, gross - fee, reason))
            i = int(np.searchsorted(ts, exit_ts, side="right"))
            break
        else:
            break
    return trades


def summarize(trades: list[EventTrade]) -> dict[str, float | int]:
    returns = np.asarray([trade.net_return for trade in trades])
    equity = np.cumprod(1.0 + returns) if len(returns) else np.array([1.0])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    return {"trades": len(trades), "net_cumulative_return": float(equity[-1] - 1.0), "net_mean_return": float(returns.mean()) if len(returns) else 0.0, "max_drawdown": float(drawdown.min())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-bps-per-leg", type=float, default=20.0)
    parser.add_argument("--output", type=Path, default=Path("btc_hype_trade_events.json"))
    args = parser.parse_args()
    config = EventConfig(cost_bps_per_leg=args.cost_bps_per_leg)
    btc, hype = load_trades("BTC", source="local", limit=None), load_trades("HYPE", source="local", limit=None)
    trades = simulate(btc, hype, config)
    args.output.write_text(json.dumps([asdict(trade) for trade in trades], indent=2) + "\n")
    print(json.dumps({"config": asdict(config), "data": {"btc_trades": len(btc), "hype_trades": len(hype)}, "result": summarize(trades)}, indent=2))


if __name__ == "__main__":
    main()
