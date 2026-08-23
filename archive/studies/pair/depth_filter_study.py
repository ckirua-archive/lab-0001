#!/usr/bin/env python3
"""Causal daily-fold study of HYPEUSDT aggregate-band depth filters.

This is deliberately an aggregate-band approximation: Binance Vision ``bookDepth``
contains depth aggregated by percentage band, not L3 order/queue events.  The
fill rule is the existing band-depth proxy: a quote fills only when subsequent
aggressive trade volume crosses its +/-20 bp band and clears 0.1% of displayed
band depth.  It is not an estimate of queue position or executable live PnL.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np

from binance_band_mm import Config, depth_frames, download_csv
from mm_inventory import RiskConfig, plan

SYMBOL = "HYPEUSDT"
# Kept chronological and disjoint.  Every configuration starts each fold flat.
FOLDS = tuple((date(2026, 3, 27) + timedelta(days=offset)).isoformat() for offset in range(5))
STARTING_EQUITY = 100.0
MAX_LEVERAGE = 2.0
MAKER_FEE_BPS = 1.0
QUOTE_BPS = 20.0
QUEUE_FRACTION = 0.001
CLIP_BASE = 1.0
DAILY_LOSS_LIMIT = 3.0


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Fixed, predeclared causal quote-suppression thresholds."""

    name: str
    description: str
    imbalance_threshold: float | None = None
    flow_window_ms: int | None = None
    flow_threshold: float | None = None
    volatility_lookback: int | None = None
    volatility_threshold_bps: float | None = None


CONFIGURATIONS = (
    FilterConfig("baseline", "No additional quote suppression."),
    FilterConfig(
        "depth_imbalance_20pct",
        "Suppress bids when displayed -20 bp/+20 bp depth imbalance is <= -20%; suppress asks at >= +20%.",
        imbalance_threshold=0.20,
    ),
    FilterConfig(
        "flow_30s_35pct",
        "Use only aggTrades strictly before the snapshot: suppress bids when trailing 30 s signed aggressive quantity share is <= -35%; suppress asks at >= +35%.",
        flow_window_ms=30_000,
        flow_threshold=0.35,
    ),
    FilterConfig(
        "volatility_30snap_25bps",
        "Suppress both sides when trailing 30-snapshot realized log-return volatility is >= 25 bp.",
        volatility_lookback=30,
        volatility_threshold_bps=25.0,
    ),
    FilterConfig(
        "combined_depth_flow_vol",
        "Apply all three fixed suppressions: 20% depth imbalance, 30 s 35% signed flow, and 30-snapshot 25 bp volatility.",
        imbalance_threshold=0.20,
        flow_window_ms=30_000,
        flow_threshold=0.35,
        volatility_lookback=30,
        volatility_threshold_bps=25.0,
    ),
)


def _trade_arrays(trades: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    timestamps = np.asarray([int(row["transact_time"]) for row in trades], dtype=np.int64)
    prices = np.asarray([float(row["price"]) for row in trades], dtype=float)
    quantities = np.asarray([float(row["quantity"]) for row in trades], dtype=float)
    # buyer-maker means the aggressor sold; signed quantity is negative for sells.
    signed_quantities = np.where(
        np.asarray([row["is_buyer_maker"].lower() == "true" for row in trades]),
        -quantities,
        quantities,
    )
    return timestamps, prices, quantities, signed_quantities


def _max_drawdown(equity_path: Iterable[float]) -> float:
    peak = -float("inf")
    worst = 0.0
    for equity in equity_path:
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return worst


def replay_fold(
    day: str,
    filt: FilterConfig,
    *,
    frames: list[tuple[int, float, float, float]],
    trades: list[dict[str, str]],
) -> dict[str, float | int | str | bool]:
    """Replay one day, never using trades or snapshots at/after the quote time."""
    if len(frames) < 2:
        raise ValueError(f"{day}: fewer than two usable +/-0.2% depth snapshots")

    timestamps, prices, quantities, signed_quantities = _trade_arrays(trades)
    risk = RiskConfig(
        equity_usdc=STARTING_EQUITY,
        max_leverage=MAX_LEVERAGE,
        daily_loss_limit_usdc=DAILY_LOSS_LIMIT,
        max_clip_base=CLIP_BASE,
    )
    inventory = 0.0
    cash = 0.0
    fill_count = 0
    suppressed_bid = 0
    suppressed_ask = 0
    stopped = False
    equity_path = [STARTING_EQUITY]
    previous_mid = frames[0][1]
    variance = 0.0
    returns: deque[float] = deque(maxlen=filt.volatility_lookback or 1)

    # Pointers maintain a causal trailing aggTrade window.  At quote timestamp
    # ts, only rows with transact_time < ts are present in these totals.
    flow_left = 0
    flow_right = 0
    flow_signed = 0.0
    flow_abs = 0.0

    for index, ((ts, mid, bid_depth, ask_depth), (next_ts, _, _, _)) in enumerate(zip(frames, frames[1:])):
        equity = STARTING_EQUITY + cash + inventory * mid
        if equity <= STARTING_EQUITY - DAILY_LOSS_LIMIT:
            cash += inventory * mid
            inventory = 0.0
            stopped = True
            equity_path.append(STARTING_EQUITY + cash)
            break

        log_return = float(np.log(mid / previous_mid))
        previous_mid = mid
        variance = 0.94 * variance + 0.06 * log_return * log_return
        returns.append(log_return)
        sized = plan(mid, float(np.sqrt(variance * 30.0)), inventory, risk)
        bid_size = sized.bid_size
        ask_size = sized.ask_size

        imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth)
        if filt.imbalance_threshold is not None:
            if imbalance <= -filt.imbalance_threshold:
                bid_size = 0.0
                suppressed_bid += 1
            if imbalance >= filt.imbalance_threshold:
                ask_size = 0.0
                suppressed_ask += 1

        flow_share: float | None = None
        if filt.flow_window_ms is not None:
            while flow_right < len(timestamps) and timestamps[flow_right] < ts:
                flow_signed += float(signed_quantities[flow_right])
                flow_abs += float(quantities[flow_right])
                flow_right += 1
            cutoff = ts - filt.flow_window_ms
            while flow_left < flow_right and timestamps[flow_left] < cutoff:
                flow_signed -= float(signed_quantities[flow_left])
                flow_abs -= float(quantities[flow_left])
                flow_left += 1
            flow_share = flow_signed / flow_abs if flow_abs else 0.0
            if flow_share <= -filt.flow_threshold:
                bid_size = 0.0
                suppressed_bid += 1
            if flow_share >= filt.flow_threshold:
                ask_size = 0.0
                suppressed_ask += 1

        realized_vol_bps: float | None = None
        if filt.volatility_lookback is not None:
            # The deque contains returns through the current snapshot only.
            realized_vol_bps = float(np.sqrt(np.sum(np.square(returns))) * 1e4)
            if len(returns) == filt.volatility_lookback and realized_vol_bps >= filt.volatility_threshold_bps:
                bid_size = 0.0
                ask_size = 0.0
                suppressed_bid += 1
                suppressed_ask += 1

        bid = mid * (1.0 - QUOTE_BPS / 1e4)
        ask = mid * (1.0 + QUOTE_BPS / 1e4)
        first_trade = int(np.searchsorted(timestamps, ts, side="right"))
        last_trade = int(np.searchsorted(timestamps, next_ts, side="right"))
        interval_prices = prices[first_trade:last_trade]
        interval_quantities = quantities[first_trade:last_trade]
        interval_signed = signed_quantities[first_trade:last_trade]
        sells_through_bid = interval_quantities[(interval_signed < 0.0) & (interval_prices <= bid)].sum()
        buys_through_ask = interval_quantities[(interval_signed > 0.0) & (interval_prices >= ask)].sum()

        if bid_size > 0.0 and inventory + bid_size <= sized.max_inventory_base and sells_through_bid >= bid_depth * QUEUE_FRACTION:
            inventory += bid_size
            cash -= bid_size * bid * (1.0 + MAKER_FEE_BPS / 1e4)
            fill_count += 1
        if ask_size > 0.0 and inventory - ask_size >= -sized.max_inventory_base and buys_through_ask >= ask_depth * QUEUE_FRACTION:
            inventory -= ask_size
            cash += ask_size * ask * (1.0 - MAKER_FEE_BPS / 1e4)
            fill_count += 1
        equity_path.append(STARTING_EQUITY + cash + inventory * mid)

    terminal_mark = frames[-1][1]
    pnl = cash + inventory * terminal_mark
    return {
        "date": day,
        "pnl_usdt": float(pnl),
        "return_pct": float(pnl / STARTING_EQUITY * 100.0),
        "max_drawdown_usdt": float(_max_drawdown(equity_path)),
        "max_drawdown_pct": float(_max_drawdown(equity_path) / STARTING_EQUITY * 100.0),
        "fill_count": fill_count,
        "ending_inventory_base": float(inventory),
        "ending_mark": float(terminal_mark),
        "frames": len(frames),
        "trades": len(trades),
        "suppressed_bid_snapshots": suppressed_bid,
        "suppressed_ask_snapshots": suppressed_ask,
        "daily_loss_stop": stopped,
    }


def _summary(folds: list[dict[str, float | int | str | bool]]) -> dict[str, float | int]:
    pnl = np.asarray([float(fold["pnl_usdt"]) for fold in folds])
    fold_equity = np.concatenate(([STARTING_EQUITY], STARTING_EQUITY + np.cumsum(pnl)))
    return {
        "folds": len(folds),
        "total_pnl_usdt": float(pnl.sum()),
        "mean_fold_pnl_usdt": float(pnl.mean()),
        "positive_folds": int((pnl > 0.0).sum()),
        "worst_fold_pnl_usdt": float(pnl.min()),
        "aggregate_fold_drawdown_usdt": float(_max_drawdown(fold_equity)),
        "total_fill_count": int(sum(int(fold["fill_count"]) for fold in folds)),
        "ending_equity_usdt": float(fold_equity[-1]),
    }


def _conclusion(summary: dict[str, float | int]) -> str:
    # A deliberately strict screen: positive total and >=4/5 positive independent folds.
    accepted = summary["total_pnl_usdt"] > 0.0 and summary["positive_folds"] >= 4
    return "ACCEPT" if accepted else "REJECT"


def _markdown(output: dict) -> str:
    lines = [
        "# HYPEUSDT Aggregate-Band Depth Filter Study",
        "",
        "## Scope and execution proxy",
        "",
        "This is **not L3**. Binance Vision `bookDepth` reports aggregate depth at percentage bands, so the study cannot observe order priority, cancellations, queue position, or exact book state. It uses the existing aggregate-band proxy: at each depth snapshot, a ±20 bp quote can fill only if subsequent `aggTrades` through that band clear 0.1% of the displayed ±20 bp depth. A fill pays 1 bp maker fee. The fold ends with remaining inventory marked at the final mid (no invented terminal liquidation); that mark is a proxy assumption.",
        "",
        "Each of five chronological, disjoint UTC daily folds starts flat with $100, a 2x ($200) gross-notional cap, volatility/risk-budget sizing from `mm_inventory.plan`, and a $3 daily equity stop. A quote at timestamp `t` uses the current depth snapshot, aggTrades strictly before `t` for flow, and returns through `t` for volatility. Trades in `[t, next_snapshot]` are used only to test the already-posted quote's fill proxy.",
        "",
        "## Fixed configurations",
        "",
    ]
    for item in output["configurations"]:
        cfg = item["config"]
        lines.append(f"- **{cfg['name']}** — {cfg['description']}")
    lines.extend(["", "## Results", ""])
    for item in output["configurations"]:
        cfg = item["config"]
        summary = item["summary"]
        lines.extend([
            f"### {cfg['name']} — **{item['conclusion']}**",
            "",
            "| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for fold in item["folds"]:
            lines.append(
                f"| {fold['date']} | {fold['pnl_usdt']:.4f} | {fold['return_pct']:.3f}% | "
                f"{fold['max_drawdown_usdt']:.4f} ({fold['max_drawdown_pct']:.3f}%) | {fold['fill_count']} | "
                f"{fold['suppressed_bid_snapshots']} | {fold['suppressed_ask_snapshots']} |"
            )
        lines.extend([
            "",
            f"Total PnL: **{summary['total_pnl_usdt']:.4f} USDT**; positive folds: **{summary['positive_folds']}/{summary['folds']}**; "
            f"worst fold: **{summary['worst_fold_pnl_usdt']:.4f} USDT**; aggregate chronological-fold drawdown: "
            f"**{summary['aggregate_fold_drawdown_usdt']:.4f} USDT**; fills: **{summary['total_fill_count']}**; "
            f"ending equity: **{summary['ending_equity_usdt']:.4f} USDT**.",
            "",
        ])
    lines.extend([
        "## Conclusion",
        "",
        "The stated ACCEPT screen requires positive aggregate PnL and at least four positive daily folds after the modeled fee. This is only a rejection/triage screen for an aggregate-band approximation; even an ACCEPT is not evidence of executable L3 market-making profitability.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    cached_days: dict[str, tuple[list[tuple[int, float, float, float]], list[dict[str, str]]]] = {}
    for day in FOLDS:
        # These existing helpers download Binance Vision daily bookDepth and aggTrades.
        frames = depth_frames(download_csv("bookDepth", SYMBOL, day))
        trades = download_csv("aggTrades", SYMBOL, day)
        cached_days[day] = (frames, trades)

    configurations = []
    for filt in CONFIGURATIONS:
        folds = [replay_fold(day, filt, frames=cached_days[day][0], trades=cached_days[day][1]) for day in FOLDS]
        summary = _summary(folds)
        configurations.append({
            "config": asdict(filt),
            "folds": folds,
            "summary": summary,
            "conclusion": _conclusion(summary),
        })

    output = {
        "study": "Causal HYPEUSDT Binance USD-M aggregate-band depth filter study",
        "warning": "Aggregate +/-20 bp bookDepth approximation, not L3 queue simulation or executable live PnL.",
        "data_source": "Binance Vision USD-M daily bookDepth and aggTrades",
        "folds_utc": list(FOLDS),
        "execution": {
            "starting_equity_usdt": STARTING_EQUITY,
            "max_leverage": MAX_LEVERAGE,
            "max_gross_notional_usdt": STARTING_EQUITY * MAX_LEVERAGE,
            "daily_loss_limit_usdt": DAILY_LOSS_LIMIT,
            "quote_bps": QUOTE_BPS,
            "queue_fraction_of_displayed_band_depth": QUEUE_FRACTION,
            "maker_fee_bps": MAKER_FEE_BPS,
            "terminal_inventory_treatment": "Marked at final fold mid; no unobserved terminal liquidation is assumed.",
        },
        "causality": {
            "depth": "Current bookDepth snapshot is used to decide the quote.",
            "flow": "Trailing aggTrade window includes only transact_time strictly before quote timestamp.",
            "volatility": "Trailing snapshot log returns through quote timestamp only.",
            "fill": "Only post-quote aggTrades through the quoted band in the next snapshot interval test the queue proxy.",
        },
        "configurations": configurations,
        "acceptance_rule": "ACCEPT only if aggregate PnL is positive and at least 4 of 5 independent daily folds are positive after modeled fees.",
    }
    Path(__file__).with_name("depth_filter_study.json").write_text(json.dumps(output, indent=2) + "\n")
    Path(__file__).with_name("DEPTH_FILTER_STUDY.md").write_text(_markdown(output))
    print(json.dumps({item["config"]["name"]: {"conclusion": item["conclusion"], **item["summary"]} for item in configurations}, indent=2))


if __name__ == "__main__":
    main()
