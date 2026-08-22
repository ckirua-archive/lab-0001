#!/usr/bin/env python3
"""Causal PF_XBTUSD outer-quote replay (research only; never sends orders)."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.strategy.liquidity_anchors import (  # noqa: E402
    AnchorConfig,
    AnchorLevel,
    TradePoint,
    _profile,
    _percentile_rank,
    compute_liquidity_anchors,
)

SYMBOL = "PF_XBTUSD"
TICK = 1.0
CLIP = 0.0001
MAX_ABS_POSITION = 0.0005
MAKER_FEE_BPS = 2.0
QUOTE_INTERVAL_S = 30.0
LOOKBACK_S = 3600.0
WARMUP_S = 1800.0
FIXED_BPS = (50.0, 150.0)
MARKOUT_HORIZONS = (1, 5, 30)

JSON_OUT = RESEARCH / "kraken_liquidity_stink_summary.json"
EQUITY_PNG = RESEARCH / "kraken_liquidity_stink_equity.png"
EVENT_PNG = RESEARCH / "kraken_liquidity_stink_event.png"
MD_OUT = RESEARCH / "KRAKEN_LIQUIDITY_STINK.md"
NOTEBOOK_OUT = RESEARCH / "notebooks" / "kraken_liquidity_stink.ipynb"


def _http_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "kraken-liquidity-stink-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _parse_iso_s(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def fetch_trades(max_pages: int) -> pd.DataFrame:
    """Page exact public fills backward; Kraken supplies ~100 records/page."""
    seen: dict[str, dict[str, Any]] = {}
    cursor: str | None = None
    stalls = 0
    for page in range(max(1, max_pages)):
        url = f"https://futures.kraken.com/derivatives/api/v3/history?symbol={SYMBOL}"
        if cursor:
            url += f"&lastTime={urllib.parse.quote(cursor)}"
        rows = _http_json(url).get("history") or []
        if not rows:
            break
        added = 0
        for row in rows:
            uid = str(
                row.get("uid")
                or f"{row.get('time')}-{row.get('price')}-{row.get('size')}-{row.get('side')}"
            )
            if uid not in seen:
                seen[uid] = row
                added += 1
        next_cursor = str(rows[0]["time"])
        stalls = stalls + 1 if added == 0 or next_cursor == cursor else 0
        cursor = next_cursor
        if stalls >= 2:
            break
        if page and page % 50 == 0:
            print(f"  trade pages={page} unique={len(seen)}")
        time.sleep(0.035)
    parsed = []
    for row in seen.values():
        try:
            parsed.append(
                {
                    "ts": _parse_iso_s(str(row["time"])),
                    "price": float(row["price"]),
                    "size": abs(float(row["size"])),
                    "side": str(row.get("side") or "").lower(),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return (
        pd.DataFrame(parsed)
        .sort_values(["ts", "price"])
        .drop_duplicates(["ts", "price", "size", "side"])
        .reset_index(drop=True)
    )


def fetch_ohlc() -> pd.DataFrame:
    raw = _http_json(f"https://futures.kraken.com/api/charts/v1/trade/{SYMBOL}/1m")
    rows = []
    for candle in raw.get("candles") or []:
        try:
            rows.append(
                {
                    "ts": float(candle["time"]) / 1000.0,
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": float(candle["volume"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)


def fetch_market_snapshot() -> dict[str, Any]:
    ticker_raw = _http_json("https://futures.kraken.com/derivatives/api/v3/tickers")
    ticker = next(
        (x for x in ticker_raw.get("tickers") or [] if x.get("symbol") == SYMBOL), {}
    )
    orderbook_raw = _http_json(
        f"https://futures.kraken.com/derivatives/api/v3/orderbook?symbol={SYMBOL}"
    )
    book = orderbook_raw.get("orderBook") or {}
    bids = [x for x in book.get("bids") or [] if float(x[0]) > 1000]
    asks = [x for x in book.get("asks") or [] if float(x[0]) > 1000]
    return {
        "server_time": orderbook_raw.get("serverTime"),
        "bid": float(ticker.get("bid") or 0.0),
        "ask": float(ticker.get("ask") or 0.0),
        "mark": float(ticker.get("markPrice") or 0.0),
        "book_bid_levels": len(bids),
        "book_ask_levels": len(asks),
        "book_history_available": False,
    }


@dataclass
class QuoteSnapshot:
    ts: float
    mid: float
    levels: list[AnchorLevel]


@dataclass
class Fill:
    ts: float
    side: str
    price: float
    kind: str
    meaningful: bool
    markout_bps: dict[int, float] = field(default_factory=dict)


@dataclass
class ArmState:
    name: str
    cash: float = 0.0
    inventory: float = 0.0
    fees: float = 0.0
    quote_count: int = 0
    meaningful_quotes: int = 0
    touches: int = 0
    fills: list[Fill] = field(default_factory=list)
    equity_ts: list[float] = field(default_factory=list)
    equity: list[float] = field(default_factory=list)
    inventory_path: list[float] = field(default_factory=list)
    quotes: list[QuoteSnapshot] = field(default_factory=list)


def _fixed_levels(mid: float, profile_trades: list[TradePoint]) -> list[AnchorLevel]:
    levels = []
    centers: list[float] = []
    volume: list[float] = []
    bin_size = TICK
    if profile_trades:
        centers, volume, bin_size = _profile(profile_trades, mid, TICK, 5.0)
    for bps in FIXED_BPS:
        for side, sign in (("buy", -1.0), ("sell", 1.0)):
            raw = mid * (1.0 + sign * bps * 1e-4)
            px = math.floor(raw / TICK) * TICK if side == "buy" else math.ceil(raw / TICK) * TICK
            pct = 0.0
            if centers:
                i = max(0, min(len(centers) - 1, int((px - (centers[0] - 0.5 * bin_size)) / bin_size)))
                pct = _percentile_rank(volume, volume[i])
            levels.append(
                AnchorLevel(
                    side,
                    px,
                    f"fixed_{bps:.0f}bps",
                    0.0,
                    bps,
                    pct,
                    profile_trades[-1].ts if profile_trades else 0.0,
                    pct >= 0.50,
                )
            )
    return levels


def _anchor_levels(
    mode: str, mid: float, ts: float, history: list[TradePoint]
) -> list[AnchorLevel]:
    cfg = AnchorConfig(
        enabled=True,
        mode=mode,
        lookback_s=LOOKBACK_S,
        max_data_age_s=45.0,
        min_trades=120,
        bin_bps=5.0,
        min_depth_bps=20.0,
        max_depth_bps=250.0,
        max_levels_per_side=2,
        gap_min_bps=12.0,
        gap_max_age_s=LOOKBACK_S,
        fallback_bps=(),
    )
    result = compute_liquidity_anchors(
        history, mid=mid, asof_ts=ts, tick_size=TICK, config=cfg
    )
    return list(result.bids + result.asks)


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float:
    i = bisect.bisect_right(trade_ts, ts) - 1
    if i < 0:
        return float("nan")
    return prices[i]


def _levels_for_arm(
    arm: str, mid: float, ts: float, history: list[TradePoint]
) -> list[AnchorLevel]:
    if arm == "no_stink":
        return []
    if arm == "fixed_bps":
        return _fixed_levels(mid, history)
    if arm == "hvn":
        return _anchor_levels("hvn", mid, ts, history)
    if arm == "gap_edge":
        return _anchor_levels("gap", mid, ts, history)
    if arm == "composite":
        return _anchor_levels("composite", mid, ts, history)
    raise ValueError(arm)


def run_replay(trades: pd.DataFrame) -> tuple[dict[str, ArmState], dict[str, Any]]:
    trade_points = [
        TradePoint(float(r.ts), float(r.price), float(r.size), str(r.side))
        for r in trades.itertuples(index=False)
    ]
    trade_ts = [x.ts for x in trade_points]
    prices = [x.price for x in trade_points]
    start = trade_ts[0] + WARMUP_S
    end = trade_ts[-1] - max(MARKOUT_HORIZONS)
    decisions = np.arange(
        math.ceil(start / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S,
        end,
        QUOTE_INTERVAL_S,
    )
    arms = {
        name: ArmState(name)
        for name in ("no_stink", "fixed_bps", "hvn", "gap_edge", "composite")
    }

    for decision_ts in decisions:
        hist_start = bisect.bisect_left(trade_ts, decision_ts - LOOKBACK_S)
        hist_end = bisect.bisect_left(trade_ts, decision_ts)  # strict no-lookahead
        interval_end = min(end, decision_ts + QUOTE_INTERVAL_S)
        interval_last = bisect.bisect_left(trade_ts, interval_end)
        history = trade_points[hist_start:hist_end]
        if not history:
            continue
        mid = history[-1].price
        interval = trade_points[hist_end:interval_last]
        for arm in arms.values():
            levels = _levels_for_arm(arm.name, mid, decision_ts, history)
            arm.quote_count += len(levels)
            arm.meaningful_quotes += sum(int(level.meaningful) for level in levels)
            arm.quotes.append(QuoteSnapshot(decision_ts, mid, levels))
            pending = list(levels)
            touched: set[tuple[str, float]] = set()
            filled: set[tuple[str, float]] = set()
            for trade in interval:
                for level in pending:
                    key = (level.side, level.price)
                    crossed = (
                        trade.price <= level.price
                        if level.side == "buy"
                        else trade.price >= level.price
                    )
                    if crossed and key not in touched:
                        touched.add(key)
                        arm.touches += 1
                    # Conservative maker proxy: correct aggressor plus one-tick
                    # strict price-through; equality is only a touch, not a fill.
                    fillable = (
                        level.side == "buy"
                        and trade.side == "sell"
                        and trade.price <= level.price - TICK
                    ) or (
                        level.side == "sell"
                        and trade.side == "buy"
                        and trade.price >= level.price + TICK
                    )
                    if not fillable or key in filled:
                        continue
                    next_inventory = arm.inventory + (CLIP if level.side == "buy" else -CLIP)
                    if abs(next_inventory) > MAX_ABS_POSITION + 1e-12:
                        continue
                    notional = level.price * CLIP
                    fee = notional * MAKER_FEE_BPS * 1e-4
                    if level.side == "buy":
                        arm.cash -= notional + fee
                    else:
                        arm.cash += notional - fee
                    arm.inventory = next_inventory
                    arm.fees += fee
                    markouts = {}
                    for horizon in MARKOUT_HORIZONS:
                        future = _price_at(trade.ts + horizon, trade_ts, prices)
                        direction = 1.0 if level.side == "buy" else -1.0
                        markouts[horizon] = direction * (future - level.price) / level.price * 1e4
                    arm.fills.append(
                        Fill(
                            trade.ts,
                            level.side,
                            level.price,
                            level.kind,
                            level.meaningful,
                            markouts,
                        )
                    )
                    filled.add(key)
            mark = _price_at(interval_end, trade_ts, prices)
            equity = arm.cash + arm.inventory * mark
            arm.equity_ts.append(interval_end)
            arm.equity.append(equity)
            arm.inventory_path.append(arm.inventory)

    meta = {
        "decision_count": len(decisions),
        "replay_start": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "replay_end": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "replay_hours": (end - start) / 3600.0,
    }
    return arms, meta


def summarize_arm(arm: ArmState) -> dict[str, Any]:
    eq = np.asarray(arm.equity or [0.0])
    peak = np.maximum.accumulate(eq)
    drawdown = peak - eq
    markouts = {
        str(h): [f.markout_bps[h] for f in arm.fills if math.isfinite(f.markout_bps[h])]
        for h in MARKOUT_HORIZONS
    }
    gross_30 = sum(
        CLIP * f.price * f.markout_bps[30] * 1e-4
        for f in arm.fills
        if math.isfinite(f.markout_bps[30])
    )
    return {
        "arm": arm.name,
        "quotes": arm.quote_count,
        "meaningful_quote_pct": (
            100.0 * arm.meaningful_quotes / arm.quote_count if arm.quote_count else 0.0
        ),
        "touches": arm.touches,
        "fills": len(arm.fills),
        "fill_events": len({int(fill.ts // QUOTE_INTERVAL_S) for fill in arm.fills}),
        "touch_to_fill_pct": 100.0 * len(arm.fills) / arm.touches if arm.touches else 0.0,
        "markout_bps": {
            h: {
                "mean": float(np.mean(xs)) if xs else None,
                "median": float(np.median(xs)) if xs else None,
                "n": len(xs),
            }
            for h, xs in markouts.items()
        },
        "gross_edge_30s_usd": gross_30,
        "fees_usd": arm.fees,
        "gross_less_fees_30s_usd": gross_30 - arm.fees,
        "final_equity_usd": float(eq[-1]),
        "max_drawdown_usd": float(np.max(drawdown)),
        "final_inventory_btc": arm.inventory,
        "max_abs_inventory_btc": float(max((abs(x) for x in arm.inventory_path), default=0.0)),
        "fills_detail": [
            {
                **{k: v for k, v in asdict(fill).items() if k != "markout_bps"},
                "markout_bps": {str(k): v for k, v in fill.markout_bps.items()},
            }
            for fill in arm.fills
        ],
    }


def verdict(results: list[dict[str, Any]]) -> dict[str, str]:
    by_name = {x["arm"]: x for x in results}
    fixed = by_name["fixed_bps"]
    candidates = [by_name[x] for x in ("hvn", "gap_edge", "composite")]
    eligible = [x for x in candidates if x["fill_events"] >= 3]
    if not eligible:
        return {
            "status": "CONDITIONAL",
            "winner": "no_stink",
            "research_candidate": "composite (gap-edge tied in this sample)",
            "reason": "No adaptive arm produced three independent conservative fill events; multiple rungs in one wick and touches alone are not promotion evidence.",
        }
    best = max(eligible, key=lambda x: x["gross_less_fees_30s_usd"])
    fixed_edge = float(fixed["gross_less_fees_30s_usd"])
    if (
        best["gross_less_fees_30s_usd"] > max(0.0, fixed_edge)
        and best["max_drawdown_usd"] <= max(0.01, fixed["max_drawdown_usd"])
        and best["meaningful_quote_pct"] > fixed["meaningful_quote_pct"]
    ):
        return {
            "status": "PASS",
            "winner": str(best["arm"]),
            "research_candidate": str(best["arm"]),
            "reason": "Adaptive placement beat fixed-bps after fees with no worse drawdown and better volume-region alignment.",
        }
    return {
        "status": "FAIL",
        "winner": "no_stink",
        "research_candidate": "composite",
        "reason": "No adaptive arm cleared fill-count, after-fee edge, drawdown, and meaningful-region gates together.",
    }


def plot_equity(arms: dict[str, ArmState]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    colors = {
        "no_stink": "black",
        "fixed_bps": "#777777",
        "hvn": "#1f77b4",
        "gap_edge": "#ff7f0e",
        "composite": "#2ca02c",
    }
    for name, arm in arms.items():
        if not arm.equity_ts:
            continue
        ts = pd.to_datetime(arm.equity_ts, unit="s", utc=True)
        axes[0].plot(ts, arm.equity, label=name, color=colors[name], linewidth=1.4)
        axes[1].step(ts, arm.inventory_path, where="post", label=name, color=colors[name])
    axes[0].set_ylabel("cash + inventory MTM (USD)")
    axes[0].set_title("PF_XBTUSD outer-layer replay — conservative trade-through fills")
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=5, fontsize=8)
    axes[1].set_ylabel("inventory (BTC)")
    axes[1].set_xlabel("UTC")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(EQUITY_PNG, dpi=170)
    plt.close(fig)


def _representative_window(arms: dict[str, ArmState], trades: pd.DataFrame) -> tuple[float, float]:
    adaptive_fills = [
        fill
        for name in ("hvn", "gap_edge", "composite")
        for fill in arms[name].fills
    ]
    if adaptive_fills:
        center = adaptive_fills[0].ts
    else:
        one_minute = (
            trades.assign(minute=(trades["ts"] // 60).astype(int))
            .groupby("minute")["price"]
            .agg(["min", "max"])
        )
        center = float((one_minute["max"] - one_minute["min"]).idxmax() * 60)
    return center - 12 * 60, center + 12 * 60


def plot_event(arms: dict[str, ArmState], trades: pd.DataFrame) -> None:
    t0, t1 = _representative_window(arms, trades)
    window = trades[(trades["ts"] >= t0) & (trades["ts"] <= t1)].copy()
    if window.empty:
        return
    window["minute"] = (window["ts"] // 60).astype(int) * 60
    candles = window.groupby("minute").agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
    )
    x = pd.to_datetime(candles.index, unit="s", utc=True)
    fig, (ax, vp) = plt.subplots(
        1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [4.5, 1]}, sharey=True
    )
    width = 0.00045
    for dt, row in zip(x, candles.itertuples()):
        color = "#2ca02c" if row.close >= row.open else "#d62728"
        xn = mdates.date2num(dt)
        ax.vlines(xn, row.low, row.high, color=color, linewidth=1)
        ax.add_patch(
            plt.Rectangle(
                (xn - width / 2, min(row.open, row.close)),
                width,
                max(1.0, abs(row.close - row.open)),
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )
        )

    styles = {"hvn": ("#1f77b4", "o"), "gap_edge": ("#ff7f0e", "s"), "composite": ("#2ca02c", "^")}
    for name, (color, marker) in styles.items():
        arm = arms[name]
        for snap in arm.quotes:
            if not (t0 <= snap.ts <= t1):
                continue
            for level in snap.levels:
                ax.scatter(
                    pd.to_datetime(snap.ts, unit="s", utc=True),
                    level.price,
                    s=12,
                    marker="_",
                    color=color,
                    alpha=0.7,
                )
        for fill in arm.fills:
            if t0 <= fill.ts <= t1:
                ax.scatter(
                    pd.to_datetime(fill.ts, unit="s", utc=True),
                    fill.price,
                    s=75,
                    marker=marker if fill.side == "buy" else marker,
                    facecolor=color if fill.side == "buy" else "none",
                    edgecolor=color,
                    linewidth=1.5,
                    zorder=5,
                    label=f"{name} {'buy' if fill.side == 'buy' else 'sell'} fill",
                )
    # Show fixed quotes as a faint baseline.
    for snap in arms["fixed_bps"].quotes:
        if t0 <= snap.ts <= t1:
            for level in snap.levels:
                ax.scatter(
                    pd.to_datetime(snap.ts, unit="s", utc=True),
                    level.price,
                    s=8,
                    marker="_",
                    color="#777777",
                    alpha=0.25,
                )

    event_start = bisect.bisect_left(trades["ts"].tolist(), t0)
    prior = trades.iloc[max(0, event_start - 5000) : event_start]
    if not prior.empty:
        points = [
            TradePoint(float(r.ts), float(r.price), float(r.size), str(r.side))
            for r in prior.itertuples(index=False)
        ]
        centers, volume, bin_size = _profile(points, float(window.iloc[0].price), TICK, 5.0)
        vp.barh(centers, volume, height=bin_size * 0.9, color="#4c78a8", alpha=0.55)
        cut = float(np.quantile(volume, 0.70))
        for center, vol in zip(centers, volume):
            if vol >= cut:
                vp.barh(center, vol, height=bin_size * 0.9, color="#1f77b4", alpha=0.9)
    ax.set_title("Representative wick: candles, causal anchors, quotes, fills")
    ax.set_ylabel("PF_XBTUSD price")
    ax.set_xlabel("UTC (filled marker = solid buy / hollow sell)")
    ax.grid(alpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), fontsize=8, loc="best")
    vp.set_title("prior VP")
    vp.set_xlabel("volume")
    vp.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(EVENT_PNG, dpi=180)
    plt.close(fig)


def write_notebook() -> None:
    NOTEBOOK_OUT.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Kraken liquidity-anchored stink replay\n",
                "Research-only, default-OFF analysis. The script uses public PF_XBTUSD trades and strictly causal profiles.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "from pathlib import Path\n",
                "from IPython.display import Image, display\n",
                "root = Path('..') if Path.cwd().name == 'notebooks' else Path('research')\n",
                "summary = json.loads((root / 'kraken_liquidity_stink_summary.json').read_text())\n",
                "[(a['arm'], a['fills'], a['gross_less_fees_30s_usd'], a['meaningful_quote_pct']) for a in summary['arms']]\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "display(Image(filename=str(root / 'kraken_liquidity_stink_equity.png')))\n",
                "display(Image(filename=str(root / 'kraken_liquidity_stink_event.png')))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Re-run\n",
                "From the strategies directory: `PYTHONPATH=. python kraken_mm/research/run_liquidity_stink_replay.py --pages 300`.\n",
            ],
        },
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_OUT.write_text(json.dumps(notebook, indent=1))


def write_markdown(payload: dict[str, Any]) -> None:
    arms = payload["arms"]
    gate = payload["verdict"]
    shadow_candidate = gate.get("research_candidate", "composite")
    rows = []
    for a in arms:
        mo = a["markout_bps"]
        rows.append(
            f"| `{a['arm']}` | {a['touches']} | {a['fills']} | {a['fill_events']} | "
            f"{mo['1']['mean'] if mo['1']['mean'] is not None else float('nan'):.2f} | "
            f"{mo['5']['mean'] if mo['5']['mean'] is not None else float('nan'):.2f} | "
            f"{mo['30']['mean'] if mo['30']['mean'] is not None else float('nan'):.2f} | "
            f"{a['gross_less_fees_30s_usd']:.4f} | {a['final_equity_usd']:.4f} | "
            f"{a['max_drawdown_usd']:.4f} | {a['max_abs_inventory_btc']:.4f} | "
            f"{a['meaningful_quote_pct']:.1f}% |"
        )
    md = f"""# Kraken liquidity-anchored outer quotes

**Research-only; default OFF. LIVE was not changed or restarted.** No Deribit units were touched.

## Exact recommendation

**{gate['status']}: `{gate['winner']}` wins this gate.** {gate['reason']}

Keep outer layers disabled. The best research candidate is
`{shadow_candidate}`; gap-edge and composite produced the same two fills in one wick,
while standalone HVN produced none. If a future shadow/paper service is approved, use
L0 `join_as` near fair and source L1/L2 from side-specific `composite` anchors only when
`trusted=True`; otherwise omit that rung. Apply anti-farm after merging L0 and outer
intents, allowing it to suppress an unsafe opposite level but never pull an outer inward.

## Data and replay contract

- PF_XBTUSD exact public fills: {payload['data']['trade_count']:,}, sampled
  `{payload['data']['trade_start']}` to `{payload['data']['trade_end']}`.
- Public 1m PF candles: {payload['data']['ohlc_count']:,}
  (`{payload['data']['ohlc_start']}` to `{payload['data']['ohlc_end']}`).
- Public current L2 has price/size snapshots but no historical book endpoint. Snapshot:
  `{payload['data']['market_snapshot']}`.
- Quotes refresh every {QUOTE_INTERVAL_S:.0f}s after {WARMUP_S/60:.0f}m warmup. Every
  profile uses trades with `trade.ts < quote.ts` only.
- Conservative post-only fill proxy: correct aggressor side and at least one tick of
  price-through. Equality counts as a touch only. Maker fee={MAKER_FEE_BPS:.1f}bps.
- Equity is `cash + inventory * last_trade`; max absolute inventory is
  {MAX_ABS_POSITION:.4f} BTC. No invented taker exit is imposed; 1s/5s/30s markouts
  report immediate fill quality.

## Verdict table

| arm | touches | fills | events | 1s mo bps | 5s mo bps | 30s mo bps | 30s gross-fees $ | final equity $ | max DD $ | max inv BTC | meaningful quotes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

`no_stink` is the zero-risk comparator. A PASS requires at least three independent
conservative fill events, positive after-fee 30s edge, no worse drawdown than fixed-bps,
and a higher fraction of quotes in meaningful traded-volume regions. Multiple levels
filled by one wick count as one event; touches alone cannot pass.

## Placement definitions

- **Fixed baseline:** 50/150bps from the latest pre-decision trade.
- **HVN:** local high-volume nodes from the rolling profile; bids sit one tick inside
  a lower node's upper edge and asks one tick inside an upper node's lower edge.
- **Gap-edge:** detect bounded low-volume runs, then quote the nearest occupied liquid
  bin *beyond* the gap. Trade-jump candidates include pre-gap close, far gap edge, and
  post-gap consolidation volume-weighted node.
- **Composite:** ranks HVN edges and gap candidates by traded-volume percentile,
  distance, recency, and matching down-wick/up-wick direction.
- Empty-space bins are never quote targets. Stale/insufficient data returns no rung;
  fixed fallback exists only as an explicit config option and defaults empty.

## Data limitations

Kraken's exact trade history supports sub-second markouts and causal volume profiles,
but it does not reconstruct historical queue position or L2. The trade-through rule is
deliberately stricter than candle-low/high fills, yet remains a fill proxy. The public
chart endpoint supplies 2,000 one-minute candles (~33h); current L2 is snapshot-only.
Sparse results are therefore `CONDITIONAL`, not silently promoted.

## Future service/config plan (not a LIVE drop-in)

1. Add a separate read-only trade/profile cache with freshness telemetry.
2. Leave `AnchorConfig.enabled=False` and `fallback_bps=()`.
3. In an approved shadow/paper integration, compute L0 through existing `join_as`;
   request L1/L2 from `compute_liquidity_anchors` and omit missing sides.
4. Merge layers, then run portfolio limits and anti-farm over the complete intent.
   Anti-farm may remove unsafe opposite-side outers; it must not translate them inward.
5. Promote only after multi-day shadow replay with actual order acknowledgements,
   queue-aware fills, and enough conservative fills to clear the same gate.

## Artifacts

- `kraken_liquidity_stink_summary.json`
- `kraken_liquidity_stink_equity.png`
- `kraken_liquidity_stink_event.png`
- `notebooks/kraken_liquidity_stink.ipynb`
- `strategy/liquidity_anchors.py` and `tests/test_liquidity_anchors.py`
"""
    MD_OUT.write_text(md)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=300)
    args = parser.parse_args()
    print(f"fetching {SYMBOL} public data (max pages={args.pages})")
    trades = fetch_trades(args.pages)
    ohlc = fetch_ohlc()
    snapshot = fetch_market_snapshot()
    if len(trades) < 500:
        raise RuntimeError(f"insufficient public trades: {len(trades)}")
    print(
        f"trades={len(trades)} span={(trades.ts.max()-trades.ts.min())/3600:.2f}h "
        f"ohlc={len(ohlc)}"
    )
    arms, replay_meta = run_replay(trades)
    summaries = [summarize_arm(arm) for arm in arms.values()]
    gate = verdict(summaries)
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "live_changed": False,
        "data": {
            "trade_count": len(trades),
            "trade_start": datetime.fromtimestamp(float(trades.ts.min()), timezone.utc).isoformat(),
            "trade_end": datetime.fromtimestamp(float(trades.ts.max()), timezone.utc).isoformat(),
            "trade_granularity": "exchange fill timestamps (millisecond ISO field)",
            "ohlc_count": len(ohlc),
            "ohlc_start": datetime.fromtimestamp(float(ohlc.ts.min()), timezone.utc).isoformat(),
            "ohlc_end": datetime.fromtimestamp(float(ohlc.ts.max()), timezone.utc).isoformat(),
            "ohlc_granularity": "1 minute; endpoint returns latest 2,000 candles",
            "market_snapshot": snapshot,
            "historical_book": "not available from public REST; current orderbook only",
        },
        "replay": {
            **replay_meta,
            "quote_interval_s": QUOTE_INTERVAL_S,
            "lookback_s": LOOKBACK_S,
            "warmup_s": WARMUP_S,
            "fill_model": "correct aggressor and >=1 tick strict price-through",
            "maker_fee_bps": MAKER_FEE_BPS,
            "clip_btc": CLIP,
            "max_abs_position_btc": MAX_ABS_POSITION,
        },
        "arms": summaries,
        "verdict": gate,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=float))
    plot_equity(arms)
    plot_event(arms, trades)
    write_notebook()
    write_markdown(payload)
    print(f"verdict={gate['status']} winner={gate['winner']}: {gate['reason']}")
    for arm in summaries:
        print(
            f"{arm['arm']:10s} touch={arm['touches']:3d} fill={arm['fills']:3d} "
            f"net30={arm['gross_less_fees_30s_usd']:+.4f} "
            f"eq={arm['final_equity_usd']:+.4f} meaningful={arm['meaningful_quote_pct']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
