#!/usr/bin/env python3
"""Liquidation-cluster signal + paper equity on a **trade/tick clock** (research only).

Why this exists
---------------
The earlier ``run_liq_reversal_equity.py`` path used Binance UM **1m klines** +
wick-proxy at candle extremes. That is the wrong resolution for join_as MM:
fills were next-bar OHLC wick-through, and markouts were bar proxies that
anti-correlated with equity. UM ``allForceOrders`` REST is retired and there
is still no multi-day ``!forceOrder@arr`` archive in-repo.

This harness is tick-first:

1. Load Kraken PF public trade history (the tape the MM actually quotes).
2. Prefer real liquidations: UM forceOrder JSONL if present, else Kraken
   ``type=liquidation`` / ``partial liquidation`` prints from the PF tape.
3. If real liq notionals are too sparse to arm the UM-tuned tracker, add a
   loudly labeled **tick-window wick-proxy** (short windows, not 1m candles).
4. Evaluate on a 1s decision clock; paper-fill with aggressor trade-through;
   report fill-conditional 1s / 5s / 30s markouts from subsequent trades.

LIVE quoting is not touched. Sparse filter default-off for LIVE.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.run_liq_reversal_equity import (  # noqa: E402
    CLIP_USD,
    FADE_HOLD_BARS,
    LATE_CASCADE_FRAC,
    LATE_CASCADE_MIN_AGE_S,
    MAKER_FEE_BPS,
    PLOT_POLICIES,
    POLICIES,
    RECOMMENDED_FILTER,
    Bar,
    _arm_rows,
    _fade_hold_sides,
    _quote_plan,
    _signed_markout_bps,
    _sparse_from_knobs,
    chronological_split_stats,
    frame_event_stats,
    leave_one_out_markout,
    load_force_order_jsonl,
    tracker_cfg,
)
from kraken_mm.strategy.liq_reversal import (  # noqa: E402
    LiqPrint,
    LiqReversalTracker,
    LiqSparseFilterConfig,
    count_regime_episodes,
    default_sparse_presets,
    is_late_cascade,
    parse_kraken_liq_trade,
    parse_underlying,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "research" / "out"
CACHE = OUT / "tick_cache"
BP = 1e-4
UA = {"User-Agent": "kraken-mm-liq-tick-equity/1.0"}
FUTURES_HISTORY = "https://futures.kraken.com/derivatives/api/v3/history"

# Decision / hold on a second clock (2 × 1m hold → 120s).
DECISION_S = 1.0
FADE_HOLD_S = float(FADE_HOLD_BARS) * 60.0
MARKOUT_HORIZONS_S = (1.0, 5.0, 30.0)
TICK_WICK_WINDOW_S = 5.0
DEFAULT_TRADE_PAGES = 600  # ~60k prints; hours of PF tape depending on activity
SYMBOL_MAP = {
    "PF_XBTUSD": ("XBT", "BTCUSDT"),
    "PF_ETHUSD": ("ETH", "ETHUSDT"),
    "BTCUSDT": ("XBT", "BTCUSDT"),
    "ETHUSDT": ("ETH", "ETHUSDT"),
    "XBT": ("XBT", "BTCUSDT"),
    "ETH": ("ETH", "ETHUSDT"),
}


@dataclass(frozen=True)
class TradePrint:
    ts: float
    price: float
    size: float
    side: str  # aggressor buy|sell
    kind: str = "fill"
    uid: str = ""


def _parse_ts(raw: object) -> float | None:
    if isinstance(raw, (int, float)):
        ts = float(raw)
        if ts > 1e12:
            ts /= 1000.0
        return ts if ts > 0 else None
    if isinstance(raw, str) and raw:
        t = raw.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(t)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def _get_json(url: str, *, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def fetch_kraken_pf_trades(
    symbol: str,
    *,
    max_pages: int = DEFAULT_TRADE_PAGES,
    sleep_s: float = 0.015,
) -> list[TradePrint]:
    """Page Kraken Futures public history backward (exact fills)."""
    seen: dict[str, TradePrint] = {}
    cursor: str | None = None
    stalls = 0
    for _ in range(max(1, int(max_pages))):
        url = f"{FUTURES_HISTORY}?symbol={urllib.parse.quote(symbol)}"
        if cursor:
            url += f"&lastTime={urllib.parse.quote(cursor)}"
        try:
            rows = (_get_json(url) or {}).get("history") or []
        except (OSError, ValueError, urllib.error.URLError, TimeoutError):
            break
        if not rows:
            break
        added = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            uid = str(
                row.get("uid")
                or f"{row.get('time')}-{row.get('price')}-{row.get('size')}-{row.get('side')}"
            )
            ts = _parse_ts(row.get("time"))
            try:
                price = float(row.get("price") or 0.0)
                size = abs(float(row.get("size") or 0.0))
            except (TypeError, ValueError):
                continue
            side_raw = str(row.get("side") or "").lower()
            side = (
                "buy"
                if side_raw.startswith("b")
                else ("sell" if side_raw.startswith("s") else "")
            )
            kind = str(row.get("type") or "fill").strip().lower() or "fill"
            if ts is None or price <= 0.0 or size <= 0.0 or side not in ("buy", "sell"):
                continue
            if uid not in seen:
                seen[uid] = TradePrint(
                    ts=ts, price=price, size=size, side=side, kind=kind, uid=uid
                )
                added += 1
        next_cursor = str(rows[0].get("time") or "")
        stalls = stalls + 1 if added == 0 or next_cursor == cursor else 0
        cursor = next_cursor
        if stalls >= 2 or not cursor:
            break
        if sleep_s > 0:
            time.sleep(sleep_s)
    return sorted(seen.values(), key=lambda t: (t.ts, t.price, t.size))


def cache_path(symbol: str, pages: int) -> Path:
    return CACHE / f"{symbol}_trades_p{pages}.jsonl"


def load_or_fetch_trades(
    symbol: str,
    *,
    max_pages: int,
    refresh: bool = False,
) -> tuple[list[TradePrint], str]:
    path = cache_path(symbol, max_pages)
    if path.is_file() and not refresh:
        out: list[TradePrint] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                out.append(
                    TradePrint(
                        ts=float(row["ts"]),
                        price=float(row["price"]),
                        size=float(row["size"]),
                        side=str(row["side"]),
                        kind=str(row.get("kind") or "fill"),
                        uid=str(row.get("uid") or ""),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        if out:
            return sorted(out, key=lambda t: (t.ts, t.price)), f"cache:{path.name}"
    trades = fetch_kraken_pf_trades(symbol, max_pages=max_pages)
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in trades:
            fh.write(
                json.dumps(
                    {
                        "ts": t.ts,
                        "price": t.price,
                        "size": t.size,
                        "side": t.side,
                        "kind": t.kind,
                        "uid": t.uid,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
    return trades, f"kraken_history:{symbol}:pages={max_pages}"


def trades_to_liq_prints(
    trades: Sequence[TradePrint],
    *,
    symbol: str,
) -> list[LiqPrint]:
    """Map Kraken history liquidation rows → LiqPrint (full + partial)."""
    out: list[LiqPrint] = []
    for t in trades:
        row = {
            "type": t.kind,
            "symbol": symbol,
            "side": t.side,
            "price": t.price,
            "size": t.size,
            "time": t.ts,
            "uid": t.uid or f"kraken-{symbol}-{t.ts}-{t.price}-{t.size}",
        }
        p = parse_kraken_liq_trade(row, symbol=symbol)
        if p is not None:
            out.append(p)
    return out


def tick_wick_proxy_prints(
    trades: Sequence[TradePrint],
    *,
    symbol: str,
    underlying: str,
    window_s: float = TICK_WICK_WINDOW_S,
) -> list[LiqPrint]:
    """Wick-proxy from short tick windows — NOT 1m candles. Loudly labeled."""
    if not trades or window_s <= 0:
        return []
    prints: list[LiqPrint] = []
    t0 = trades[0].ts
    t1 = trades[-1].ts
    # Bucket trades by window index.
    buckets: dict[int, list[TradePrint]] = {}
    for tr in trades:
        idx = int((tr.ts - t0) // window_s)
        buckets.setdefault(idx, []).append(tr)
    for idx, rows in buckets.items():
        if len(rows) < 3:
            continue
        prices = [r.price for r in rows]
        hi = max(prices)
        lo = min(prices)
        open_px = rows[0].price
        close_px = rows[-1].price
        mid = 0.5 * (hi + lo)
        if mid <= 0:
            continue
        body_hi = max(open_px, close_px)
        body_lo = min(open_px, close_px)
        lower_bps = max(0.0, (body_lo - lo) / mid / BP)
        upper_bps = max(0.0, (hi - body_hi) / mid / BP)
        vol_usd = sum(r.price * r.size for r in rows)
        win_ts = t0 + idx * window_s
        for side, wick_bps, px in (
            ("sell", lower_bps, lo),
            ("buy", upper_bps, hi),
        ):
            if wick_bps < 6.0 or vol_usd <= 0:
                continue
            notional = vol_usd * min(0.35, wick_bps / 30.0)
            if notional < 5_000:
                continue
            n = 3 if wick_bps < 15 else 5
            chunk = notional / n
            for k in range(n):
                ts = win_ts + 0.2 + k * (window_s / (n + 1))
                qty = chunk / px
                prints.append(
                    LiqPrint(
                        ts=min(ts, t1),
                        symbol=symbol,
                        underlying=underlying,
                        side=side,
                        price=px * (1.0 + (0.00005 * k if side == "buy" else -0.00005 * k)),
                        qty=qty,
                        notional=chunk,
                        source="tick_wick_proxy",
                        event_id=f"twp-{symbol}-{idx}-{side}-{k}",
                    )
                )
    return prints


def build_second_bars(trades: Sequence[TradePrint], *, step_s: float = DECISION_S) -> list[Bar]:
    """OHLC bars on a trade clock (default 1s). Empty seconds are skipped."""
    if not trades:
        return []
    buckets: dict[int, list[TradePrint]] = {}
    for tr in trades:
        idx = int(tr.ts // step_s)
        buckets.setdefault(idx, []).append(tr)
    out: list[Bar] = []
    for idx in sorted(buckets):
        rows = buckets[idx]
        prices = [r.price for r in rows]
        out.append(
            Bar(
                ts=float(idx * step_s),
                open=float(rows[0].price),
                high=float(max(prices)),
                low=float(min(prices)),
                close=float(rows[-1].price),
                volume=float(sum(r.size for r in rows)),
            )
        )
    return out


def price_at_or_after(
    target_ts: float,
    trade_ts: Sequence[float],
    prices: Sequence[float],
) -> float | None:
    """First trade price at/after ``target_ts``; else last earlier print."""
    if not trade_ts:
        return None
    import bisect

    i = bisect.bisect_left(trade_ts, target_ts)
    if i < len(trade_ts):
        return float(prices[i])
    return float(prices[-1])


def trade_through_fill(
    *,
    quote_side: str,
    quote_px: float,
    trade: TradePrint,
    tick: float = 0.0,
) -> bool:
    """Maker fill iff correct aggressor and price trades through the resting quote.

    Same spirit as liquidity-stink / orderflow sims: a sell aggressor can hit a
    resting bid; a buy aggressor can lift a resting ask. Equality is a through
    (gateway-style); optional ``tick`` requires one tick of improvement.
    """
    if quote_side == "buy":
        return trade.side == "sell" and trade.price <= quote_px - tick
    if quote_side == "sell":
        return trade.side == "buy" and trade.price >= quote_px + tick
    return False


def evaluate_series_tick(
    bars: list[Bar],
    prints: list[LiqPrint],
    *,
    underlying: str,
    sparse: LiqSparseFilterConfig | None = None,
    late_frac: float = LATE_CASCADE_FRAC,
    late_min_age_s: float = LATE_CASCADE_MIN_AGE_S,
    exhaustion_lag_s: float | None = None,
    eval_offset_s: float = 0.5,
) -> pd.DataFrame:
    """Causal tracker eval on each decision bar (trade-clock OHLC)."""
    from dataclasses import replace

    cfg = tracker_cfg(underlying, sparse=sparse)
    if exhaustion_lag_s is not None:
        cfg = replace(cfg, exhaustion_lag_s=float(exhaustion_lag_s))
    tracker = LiqReversalTracker(cfg)
    tracker.push_many(p for p in prints if p.underlying == underlying)
    rows: list[dict[str, Any]] = []
    cascade_start: float | None = None
    for bar in bars:
        now_eval = float(bar.ts) + float(eval_offset_s)
        d = tracker.evaluate(underlying, now=now_eval, mid=bar.close)
        tracker.observe_range(underlying, bar.ts, bar.high, bar.low)
        c = d.cluster
        intensity = 0.0 if c is None else float(c.intensity)
        peak = 0.0 if c is None else float(c.peak_intensity)
        quiet = 0.0
        if c is not None and c.last_ts > 0.0:
            quiet = max(0.0, now_eval - float(c.last_ts))
        if d.regime == "cascade" and d.armed:
            if cascade_start is None:
                cascade_start = float(bar.ts)
            age = float(bar.ts) - float(cascade_start)
            late = is_late_cascade(
                intensity=intensity,
                peak_intensity=peak,
                intensity_peak_frac=late_frac,
                cascade_age_s=age,
                min_cascade_age_s=late_min_age_s,
                quiet_s=quiet,
                quiet_late_s=max(1.0, 0.5 * float(late_min_age_s)),
            )
        else:
            cascade_start = None
            age = 0.0
            late = False
        rows.append(
            {
                "ts": bar.ts,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "regime": d.regime,
                "armed": d.armed,
                "fade_side": d.fade_side,
                "withdraw_bid": d.withdraw_bid,
                "withdraw_ask": d.withdraw_ask,
                "stink_bid": d.stink_bid,
                "stink_ask": d.stink_ask,
                "reason": d.reason,
                "episode_id": int(d.episode_id),
                "notional_z": float(d.notional_z),
                "total_notional": 0.0 if c is None else c.total_notional,
                "cluster_score": 0.0 if c is None else c.cluster_score,
                "buy_notional": 0.0 if c is None else c.buy_notional,
                "sell_notional": 0.0 if c is None else c.sell_notional,
                "intensity": intensity,
                "peak_intensity": peak,
                "cascade_age_s": float(age),
                "quiet_s": float(quiet),
                "late_cascade": bool(late),
            }
        )
    return pd.DataFrame(rows)


def _fade_hold_sides_seconds(
    frame: pd.DataFrame, *, hold_s: float = FADE_HOLD_S, step_s: float = DECISION_S
) -> list[str]:
    hold_bars = max(1, int(round(hold_s / max(step_s, 1e-9))))
    return _fade_hold_sides(frame, hold_bars=hold_bars)


def simulate_equity_tick(
    frame: pd.DataFrame,
    trades: Sequence[TradePrint],
    *,
    policy: str,
    hold_s: float = FADE_HOLD_S,
    step_s: float = DECISION_S,
    markout_horizons: Sequence[float] = MARKOUT_HORIZONS_S,
) -> dict[str, Any]:
    """Paper equity with aggressor trade-through fills + tick markouts."""
    cash = pos = 0.0
    equity: list[float] = []
    eq_ts: list[float] = []
    fills = 0
    fade_fills = 0
    late_fills = 0
    fee_paid = 0.0
    n_quote = 0
    fade_pnl = 0.0
    fill_mo: dict[float, list[float]] = {h: [] for h in markout_horizons}
    if frame.empty or not trades:
        return {
            "policy": policy,
            "final_equity_usd": 0.0,
            "max_drawdown_usd": 0.0,
            "n_fills": 0,
            "n_fade_fills": 0,
            "n_late_cascade_fills": 0,
            "fade_incremental_pnl_usd": 0.0,
            "fees_usd": 0.0,
            "ending_inventory_coin": 0.0,
            "quote_coverage": 0.0,
            "fill_conditional_markout_1s_bps": None,
            "fill_conditional_markout_5s_bps": None,
            "fill_conditional_markout_30s_bps": None,
            "n_fill_markouts": 0,
            "markout_proxy_note": "no tape",
            "equity": [],
            "ts": [],
        }

    trade_ts = [t.ts for t in trades]
    trade_px = [t.price for t in trades]
    import bisect

    base_clip = CLIP_USD / max(float(frame["close"].iloc[0]), 1.0)
    hold_policies = ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory")
    hold_sides = (
        _fade_hold_sides_seconds(frame, hold_s=hold_s, step_s=step_s)
        if policy in hold_policies
        else [""] * len(frame)
    )

    for i in range(len(frame) - 1):
        row = frame.iloc[i]
        mid = float(row.close)
        t0 = float(row.ts)
        t1 = float(frame["ts"].iloc[i + 1])
        quote_bid, quote_ask, bid, ask, clip_mult = _quote_plan(
            row, policy=policy, mid=mid, hold_side=hold_sides[i]
        )
        clip_coin = base_clip * clip_mult
        on_fade = bool(hold_sides[i]) or str(row.regime) == "fade"
        on_late = bool(getattr(row, "late_cascade", False))
        if quote_bid or quote_ask:
            n_quote += 1

        # Trades strictly after decision, up to next decision.
        lo = bisect.bisect_right(trade_ts, t0)
        hi = bisect.bisect_left(trade_ts, t1)
        interval = trades[lo:hi]

        filled_buy = filled_sell = False
        fill_side = ""
        fill_px = 0.0
        fill_ts = 0.0
        for tr in interval:
            if quote_bid and not filled_buy and trade_through_fill(
                quote_side="buy", quote_px=bid, trade=tr
            ):
                filled_buy = True
                fill_side, fill_px, fill_ts = "buy", bid, tr.ts
                break
            if quote_ask and not filled_sell and trade_through_fill(
                quote_side="sell", quote_px=ask, trade=tr
            ):
                filled_sell = True
                fill_side, fill_px, fill_ts = "sell", ask, tr.ts
                break

        mark_px = float(frame["close"].iloc[i + 1])
        bar_pnl0 = cash + pos * mark_px
        if filled_buy:
            fee = clip_coin * bid * MAKER_FEE_BPS * BP
            pos += clip_coin
            cash -= clip_coin * bid + fee
            fee_paid += fee
            fills += 1
            if on_fade or (
                policy in ("G_late_cascade_join", "H_cascade_inventory") and on_late
            ):
                fade_fills += 1
            if on_late:
                late_fills += 1
        elif filled_sell:
            fee = clip_coin * ask * MAKER_FEE_BPS * BP
            pos -= clip_coin
            cash += clip_coin * ask - fee
            fee_paid += fee
            fills += 1
            if on_fade or (
                policy in ("G_late_cascade_join", "H_cascade_inventory") and on_late
            ):
                fade_fills += 1
            if on_late:
                late_fills += 1

        marked = cash + pos * mark_px
        if on_fade and (filled_buy or filled_sell):
            fade_pnl += marked - bar_pnl0
        if fill_side and fill_px > 0.0 and fill_ts > 0.0:
            for h in markout_horizons:
                mpx = price_at_or_after(fill_ts + h, trade_ts, trade_px)
                mo = _signed_markout_bps(fill_side, fill_px, mpx or 0.0)
                if mo is not None:
                    fill_mo[h].append(mo)
        equity.append(marked)
        eq_ts.append(t1)

    eq = np.array(equity, dtype=float) if equity else np.array([0.0])
    peak = np.maximum.accumulate(eq)
    dd = float(np.max(peak - eq)) if len(eq) else 0.0

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    return {
        "policy": policy,
        "final_equity_usd": float(eq[-1]),
        "max_drawdown_usd": dd,
        "n_fills": int(fills),
        "n_fade_fills": int(fade_fills),
        "n_late_cascade_fills": int(late_fills),
        "fade_incremental_pnl_usd": float(fade_pnl),
        "fees_usd": float(fee_paid),
        "ending_inventory_coin": float(pos),
        "quote_coverage": float(n_quote / max(len(frame) - 1, 1)),
        "fill_conditional_markout_1s_bps": _mean(fill_mo.get(1.0, [])),
        "fill_conditional_markout_5s_bps": _mean(fill_mo.get(5.0, [])),
        "fill_conditional_markout_30s_bps": _mean(fill_mo.get(30.0, [])),
        # Compatibility aliases used by older summary / notebook cells.
        "fill_conditional_markout_1m_bps": _mean(fill_mo.get(30.0, [])),
        "fill_conditional_markout_open_proxy_bps": _mean(fill_mo.get(1.0, [])),
        "fill_conditional_markout_midbar_proxy_bps": _mean(fill_mo.get(5.0, [])),
        "n_fill_markouts": len(fill_mo.get(1.0, [])),
        "markout_proxy_note": (
            "Fill-conditional markouts from subsequent PF trades at +1s/+5s/+30s "
            "(not 1m OHLC proxies). Aliases: open_proxy→1s, midbar→5s, 1m→30s."
        ),
        "equity": eq.tolist(),
        "ts": eq_ts,
    }


def fade_episode_table_tick(
    frame: pd.DataFrame,
    trades: Sequence[TradePrint],
    *,
    policies: tuple[str, ...] = (
        "C_fade_onesided",
        "D_fade_stink_only",
        "E_fade_join",
        "F_episode_hold",
        "G_late_cascade_join",
        "H_cascade_inventory",
    ),
    hold_s: float = FADE_HOLD_S,
    step_s: float = DECISION_S,
) -> list[dict[str, Any]]:
    if len(frame) < 2 or not trades:
        return []
    import bisect

    hold = _fade_hold_sides_seconds(frame, hold_s=hold_s, step_s=step_s)
    base_clip = CLIP_USD / max(float(frame["close"].iloc[0]), 1.0)
    trade_ts = [t.ts for t in trades]
    trade_px = [t.price for t in trades]
    rows: list[dict[str, Any]] = []
    for i in range(len(frame) - 1):
        row = frame.iloc[i]
        if str(row.regime) != "fade" and not bool(getattr(row, "late_cascade", False)):
            continue
        nxt = frame.iloc[i + 1]
        mid = float(row.close)
        side = str(row.fade_side)
        raw = (float(nxt.close) - mid) / mid / BP
        mo = raw if side == "buy" else -raw
        t0 = float(row.ts)
        t1 = float(nxt.ts)
        lo = bisect.bisect_right(trade_ts, t0)
        hi = bisect.bisect_left(trade_ts, t1)
        interval = trades[lo:hi]
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "episode_id": int(row.episode_id),
            "regime": str(row.regime),
            "late_cascade": bool(getattr(row, "late_cascade", False)),
            "fade_side": side,
            "notional_usd": float(row.total_notional),
            "dominance": abs(float(row.cluster_score)),
            "intensity": float(getattr(row, "intensity", 0.0)),
            "peak_intensity": float(getattr(row, "peak_intensity", 0.0)),
            "close": mid,
            "next_close": float(nxt.close),
            "signal_markout_next_bps": float(mo),
            "fills": {},
        }
        for pol in policies:
            qb, qa, bid, ask, mult = _quote_plan(
                row, policy=pol, mid=mid, hold_side=hold[i]
            )
            clip = base_clip * mult
            filled_buy = filled_sell = False
            fill_px = None
            fill_side = ""
            fill_ts = 0.0
            for tr in interval:
                if qb and trade_through_fill(quote_side="buy", quote_px=bid, trade=tr):
                    filled_buy, fill_px, fill_side, fill_ts = True, bid, "buy", tr.ts
                    break
                if qa and trade_through_fill(quote_side="sell", quote_px=ask, trade=tr):
                    filled_sell, fill_px, fill_side, fill_ts = True, ask, "sell", tr.ts
                    break
            filled = bool(filled_buy or filled_sell)
            pnl = None
            fill_mo: dict[str, Any] = {}
            if fill_px is not None and fill_side:
                fee = clip * fill_px * MAKER_FEE_BPS * BP
                if filled_buy:
                    pnl = clip * (float(nxt.close) - fill_px) - fee
                else:
                    pnl = clip * (fill_px - float(nxt.close)) - fee
                for h, name in ((1.0, "1s"), (5.0, "5s"), (30.0, "30s")):
                    mpx = price_at_or_after(fill_ts + h, trade_ts, trade_px)
                    fill_mo[f"fill_mo_{name}_bps"] = _signed_markout_bps(
                        fill_side, fill_px, mpx or 0.0
                    )
            entry["fills"][pol] = {
                "filled": filled,
                "fill_px": fill_px,
                "clip_usd": CLIP_USD * mult,
                "pnl_usd": None if pnl is None else float(pnl),
                **fill_mo,
            }
        rows.append(entry)
    return rows


def run_filter_arm_tick(
    bars: list[Bar],
    trades: Sequence[TradePrint],
    prints: list[LiqPrint],
    *,
    underlying: str,
    filter_name: str,
    sparse: LiqSparseFilterConfig,
    late_frac: float = LATE_CASCADE_FRAC,
    late_min_age_s: float = LATE_CASCADE_MIN_AGE_S,
    hold_s: float = FADE_HOLD_S,
    exhaustion_lag_s: float | None = None,
    policies: tuple[str, ...] = POLICIES,
) -> dict[str, Any]:
    frame = evaluate_series_tick(
        bars,
        prints,
        underlying=underlying,
        sparse=sparse,
        late_frac=late_frac,
        late_min_age_s=late_min_age_s,
        exhaustion_lag_s=exhaustion_lag_s,
    )
    sims = [
        simulate_equity_tick(
            frame, trades, policy=p, hold_s=hold_s, step_s=DECISION_S
        )
        for p in policies
    ]
    ranked = sorted(sims, key=lambda s: s["final_equity_usd"], reverse=True)
    stats = frame_event_stats(frame)
    # Rename signal markout note for tick clock.
    stats["signal_vs_fill_note"] = (
        "fade_markout_next_bps is next-decision-close on the 1s trade clock "
        "(not a guaranteed fill). Compare fill_conditional_markout_{1,5,30}s_bps."
    )
    return {
        "filter": filter_name,
        "n_prints": len(prints),
        "knobs": {
            "late_frac": late_frac,
            "late_min_age_s": late_min_age_s,
            "hold_s": hold_s,
            "hold_bars_equiv_1m": FADE_HOLD_BARS,
            "exhaustion_lag_s": exhaustion_lag_s,
            "quantile": sparse.notional_quantile,
            "min_dominance": sparse.min_dominance,
            "episode_ttl_s": sparse.episode_ttl_s,
            "cooldown_s": sparse.cooldown_s,
            "decision_s": DECISION_S,
        },
        **stats,
        "arms": _arm_rows(ranked),
        "winner": ranked[0]["policy"] if ranked else None,
        "frame": frame,
        "sims": sims,
    }


def _slice_sim_score(sim: dict[str, Any]) -> tuple[float, float]:
    eq = float(sim.get("final_equity_usd") or 0.0)
    mo = sim.get("fill_conditional_markout_5s_bps")
    if mo is None:
        mo = sim.get("fill_conditional_markout_1m_bps")
    mo_f = float(mo) if mo is not None else -1e9
    return eq, mo_f


def run_knob_grid_tick(
    bars: list[Bar],
    trades: Sequence[TradePrint],
    prints: list[LiqPrint],
    *,
    underlying: str,
) -> dict[str, Any]:
    n = len(bars)
    if n < 80:
        return {"n_combos": 0, "train_winner": None, "holdout": None, "rows": []}
    mid = n // 2
    train_bars = bars[:mid]
    hold_bars_list = bars[mid:]
    t_cut = hold_bars_list[0].ts
    train_prints = [p for p in prints if p.ts < t_cut]
    hold_prints = [p for p in prints if p.ts >= t_cut - 120.0]
    train_trades = [t for t in trades if t.ts < t_cut]
    hold_trades = [t for t in trades if t.ts >= t_cut - 5.0]

    grid = []
    for q in (0.85, 0.90, 0.95):
        for dom in (0.70, 0.72, 0.78):
            for ttl in (45.0, 60.0, 90.0):
                for cool in (60.0, 90.0):
                    for late_frac in (0.6, 0.7, 0.8):
                        for hold_n in (1, 2, 3):
                            for lag in (5.0, 8.0, 12.0):
                                grid.append(
                                    {
                                        "quantile": q,
                                        "min_dominance": dom,
                                        "episode_ttl_s": ttl,
                                        "cooldown_s": cool,
                                        "late_frac": late_frac,
                                        "hold_bars": hold_n,
                                        "hold_s": float(hold_n) * 60.0,
                                        "exhaustion_lag_s": lag,
                                        "late_min_age_s": LATE_CASCADE_MIN_AGE_S,
                                    }
                                )
    step = max(1, len(grid) // 24)
    grid = grid[::step][:24]
    focus = ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory", "E_fade_join")
    rows: list[dict[str, Any]] = []
    for kn in grid:
        sparse = _sparse_from_knobs(
            quantile=kn["quantile"],
            min_dominance=kn["min_dominance"],
            episode_ttl_s=kn["episode_ttl_s"],
            cooldown_s=kn["cooldown_s"],
        )
        train_arm = run_filter_arm_tick(
            train_bars,
            train_trades,
            train_prints,
            underlying=underlying,
            filter_name="grid",
            sparse=sparse,
            late_frac=kn["late_frac"],
            late_min_age_s=kn["late_min_age_s"],
            hold_s=kn["hold_s"],
            exhaustion_lag_s=kn["exhaustion_lag_s"],
            policies=focus,
        )
        train_ranked = sorted(
            train_arm["arms"], key=lambda a: _slice_sim_score(a), reverse=True
        )
        best_pol = train_ranked[0]["policy"] if train_ranked else "F_episode_hold"
        hold_arm = run_filter_arm_tick(
            hold_bars_list,
            hold_trades,
            hold_prints,
            underlying=underlying,
            filter_name="grid",
            sparse=sparse,
            late_frac=kn["late_frac"],
            late_min_age_s=kn["late_min_age_s"],
            hold_s=kn["hold_s"],
            exhaustion_lag_s=kn["exhaustion_lag_s"],
            policies=focus,
        )
        hold_by_pol = {a["policy"]: a for a in hold_arm["arms"]}
        hold_best = hold_by_pol.get(best_pol) or (
            hold_arm["arms"][0] if hold_arm["arms"] else {}
        )
        train_best = train_ranked[0] if train_ranked else {}
        rows.append(
            {
                **kn,
                "train_policy": best_pol,
                "train_equity_usd": train_best.get("final_equity_usd"),
                "train_fill_mo_5s_bps": train_best.get("fill_conditional_markout_5s_bps"),
                "train_n_fade": train_arm.get("n_fade"),
                "train_n_late": train_arm.get("n_late_cascade"),
                "holdout_equity_usd": hold_best.get("final_equity_usd"),
                "holdout_fill_mo_5s_bps": hold_best.get("fill_conditional_markout_5s_bps"),
                "holdout_n_fade_fills": hold_best.get("n_fade_fills"),
                "holdout_n_late_fills": hold_best.get("n_late_cascade_fills"),
                "holdout_n_fade": hold_arm.get("n_fade"),
                "holdout_n_late": hold_arm.get("n_late_cascade"),
            }
        )
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            float(r["holdout_equity_usd"] or -1e9),
            float(
                r["holdout_fill_mo_5s_bps"]
                if r["holdout_fill_mo_5s_bps"] is not None
                else -1e9
            ),
        ),
        reverse=True,
    )
    train_pick = max(
        rows,
        key=lambda r: (
            float(r["train_equity_usd"] or -1e9),
            float(
                r["train_fill_mo_5s_bps"]
                if r["train_fill_mo_5s_bps"] is not None
                else -1e9
            ),
        ),
        default=None,
    )
    holdout_of_train = None
    if train_pick is not None:
        holdout_of_train = {
            k: train_pick[k]
            for k in train_pick
            if k.startswith("holdout_")
            or k in ("train_policy",)
            or k
            in (
                "quantile",
                "min_dominance",
                "episode_ttl_s",
                "cooldown_s",
                "late_frac",
                "hold_bars",
                "hold_s",
                "exhaustion_lag_s",
                "late_min_age_s",
            )
        }
    return {
        "n_combos": len(rows),
        "train_selected": train_pick,
        "holdout_of_train_selected": holdout_of_train,
        "oracle_holdout_best": rows_sorted[0] if rows_sorted else None,
        "top5_holdout": rows_sorted[:5],
    }


def plot_pack_tick(
    *,
    symbol: str,
    plot_label: str,
    underlying: str,
    frame: pd.DataFrame,
    prints: list[LiqPrint],
    sims: list[dict[str, Any]],
    source: str,
    path: Path,
    filter_name: str = "none",
) -> None:
    ts = pd.to_datetime(frame["ts"], unit="s", utc=True)
    fig, axes = plt.subplots(
        3, 1, figsize=(13.5, 10.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.6]}
    )
    ax0, ax1, ax2 = axes
    ax0.plot(ts, frame["close"], color="#222", lw=1.0, label=f"{symbol} last")
    sells = [p for p in prints if p.side == "sell" and p.underlying == underlying]
    buys = [p for p in prints if p.side == "buy" and p.underlying == underlying]
    real_sells = [p for p in sells if p.source != "tick_wick_proxy"]
    real_buys = [p for p in buys if p.source != "tick_wick_proxy"]
    proxy_sells = [p for p in sells if p.source == "tick_wick_proxy"]
    proxy_buys = [p for p in buys if p.source == "tick_wick_proxy"]

    def _scatter(rows: list[LiqPrint], color: str, label: str, alpha: float, z: int) -> None:
        if not rows:
            return
        ax0.scatter(
            pd.to_datetime([p.ts for p in rows], unit="s", utc=True),
            [p.price for p in rows],
            s=np.clip([max(p.notional, 1.0) / 20_000.0 for p in rows], 10, 90),
            c=color,
            alpha=alpha,
            label=label,
            zorder=z,
        )

    _scatter(proxy_sells, "#c0392b", "tick-wick-proxy SELL", 0.18, 2)
    _scatter(proxy_buys, "#1e8449", "tick-wick-proxy BUY", 0.18, 2)
    _scatter(real_sells, "#922b21", "real liq SELL", 0.85, 4)
    _scatter(real_buys, "#196f3d", "real liq BUY", 0.85, 4)
    for regime, color in (("cascade", "#f5b7b1"), ("fade", "#d5f5e3"), ("two_way", "#fdebd0")):
        mask = frame["regime"] == regime
        if not mask.any():
            continue
        ax0.fill_between(
            ts,
            float(frame["low"].min()),
            float(frame["high"].max()),
            where=mask,
            color=color,
            alpha=0.35,
            linewidth=0,
        )
    ax0.set_ylabel("Price")
    ax0.set_title(
        f"{plot_label} ({symbol}) liquidations + cascade/fade | source={source} | filter={filter_name}"
    )
    ax0.legend(loc="upper left", fontsize=8, frameon=False)
    ax0.grid(True, alpha=0.25)

    width = pd.Timedelta(seconds=max(DECISION_S, 1.0))
    ax1.bar(ts, frame["sell_notional"], width=width, color="#c0392b", alpha=0.7, label="SELL notional")
    ax1.bar(ts, -frame["buy_notional"], width=width, color="#1e8449", alpha=0.7, label="BUY notional")
    ax1b = ax1.twinx()
    ax1b.plot(ts, frame["cluster_score"], color="#1a5276", lw=1.1, label="cluster_score")
    ax1.set_ylabel("Window notional (USD)")
    ax1b.set_ylabel("cluster_score")
    ax1.set_title("45s cluster on tick clock")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=False)
    ax1.grid(True, alpha=0.25)
    ax1.axhline(0, color="#888", lw=0.6)

    colors = {
        "A_baseline_join": "#2c3e50",
        "B_cascade_pull": "#2471a3",
        "C_fade_onesided": "#117a65",
        "D_fade_stink_only": "#af601a",
        "E_fade_join": "#6c3483",
        "F_episode_hold": "#922b21",
        "G_late_cascade_join": "#1abc9c",
        "H_cascade_inventory": "#e67e22",
    }
    for sim in [s for s in sims if s["policy"] in PLOT_POLICIES]:
        if not sim["equity"]:
            continue
        ax2.plot(
            pd.to_datetime(sim["ts"], unit="s", utc=True),
            sim["equity"],
            color=colors.get(sim["policy"], "#333"),
            lw=1.25,
            label=(
                f"{sim['policy']}  eq={sim['final_equity_usd']:.3f}  "
                f"fade_fills={sim.get('n_fade_fills', 0)}"
            ),
        )
    ax2.axhline(0.0, color="#888", lw=0.6)
    ax2.set_ylabel("Paper equity (USD)")
    ax2.set_title(
        "Policy equity | aggressor trade-through | 3 bps join | 2 bps maker | $15 clip"
    )
    ax2.legend(loc="upper left", fontsize=7, frameon=False)
    ax2.grid(True, alpha=0.25)
    ax2.set_xlabel("Time (UTC)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def resolve_symbol(raw: str) -> tuple[str, str, str]:
    """Return (pf_symbol, underlying, plot_label)."""
    key = raw.strip().upper()
    if key in ("BTC", "XBT", "BTCUSDT", "PF_XBTUSD"):
        return "PF_XBTUSD", "XBT", "BTCUSDT"
    if key in ("ETH", "ETHUSDT", "PF_ETHUSD"):
        return "PF_ETHUSD", "ETH", "ETHUSDT"
    und = parse_underlying(key)
    if und == "XBT":
        return key if key.startswith("PF_") else "PF_XBTUSD", "XBT", "BTCUSDT"
    if und == "ETH":
        return key if key.startswith("PF_") else "PF_ETHUSD", "ETH", "ETHUSDT"
    raise ValueError(f"unsupported symbol {raw!r}")


def compose_prints(
    *,
    pf_symbol: str,
    underlying: str,
    plot_label: str,
    trades: Sequence[TradePrint],
    jsonl: Path,
) -> tuple[list[LiqPrint], str, dict[str, Any]]:
    um = [
        p
        for p in load_force_order_jsonl(jsonl)
        if p.underlying == underlying or p.symbol in (plot_label, pf_symbol)
    ]
    kraken_liqs = trades_to_liq_prints(trades, symbol=pf_symbol)
    meta: dict[str, Any] = {
        "n_um_force_order": len(um),
        "n_kraken_liquidation": len(kraken_liqs),
        "kraken_liq_notional_usd": float(sum(p.notional for p in kraken_liqs)),
        "um_jsonl": str(jsonl),
        "um_jsonl_exists": jsonl.is_file(),
        "um_jsonl_bytes": jsonl.stat().st_size if jsonl.is_file() else 0,
    }
    prints: list[LiqPrint] = []
    parts: list[str] = []
    if um:
        prints.extend(um)
        parts.append(f"um_ws:{jsonl.name}({len(um)})")
    if kraken_liqs:
        prints.extend(kraken_liqs)
        parts.append(f"kraken_liq({len(kraken_liqs)})")
    # Real Kraken liqs are tiny vs UM-tuned min_notional — always add tick wick
    # proxy when UM archive is empty/sparse so the research signal can arm.
    need_proxy = len(um) < 20
    proxy: list[LiqPrint] = []
    if need_proxy:
        proxy = tick_wick_proxy_prints(
            trades, symbol=pf_symbol, underlying=underlying
        )
        prints.extend(proxy)
        parts.append(f"TICK_WICK_PROXY({len(proxy)})")
        meta["wick_proxy_warning"] = (
            "UM forceOrder archive empty/sparse; signal uses tick-window wick-proxy "
            f"({TICK_WICK_WINDOW_S:.0f}s), NOT 1m candles. Kraken liquidation prints "
            "are real but notionals are << UM cascade thresholds."
        )
    else:
        meta["wick_proxy_warning"] = None
    meta["n_tick_wick_proxy"] = len(proxy)
    prints.sort(key=lambda p: (p.ts, p.notional))
    source = "+".join(parts) if parts else "empty"
    return prints, source, meta


def run_symbol(
    raw_symbol: str,
    *,
    trade_pages: int,
    jsonl: Path,
    plot_filter: str = RECOMMENDED_FILTER,
    run_grid: bool = True,
    refresh_cache: bool = False,
) -> dict[str, Any]:
    pf_symbol, underlying, plot_label = resolve_symbol(raw_symbol)
    trades, tape_src = load_or_fetch_trades(
        pf_symbol, max_pages=trade_pages, refresh=refresh_cache
    )
    if len(trades) < 50:
        raise RuntimeError(f"insufficient PF tape for {pf_symbol}: n={len(trades)}")
    bars = build_second_bars(trades, step_s=DECISION_S)
    prints, source, liq_meta = compose_prints(
        pf_symbol=pf_symbol,
        underlying=underlying,
        plot_label=plot_label,
        trades=trades,
        jsonl=jsonl,
    )
    presets = default_sparse_presets()
    bakeoff = [
        run_filter_arm_tick(
            bars,
            trades,
            prints,
            underlying=underlying,
            filter_name=name,
            sparse=cfg,
        )
        for name, cfg in presets.items()
    ]
    chosen = next((b for b in bakeoff if b["filter"] == plot_filter), bakeoff[-1])
    png = OUT / f"liq_reversal_equity_{plot_label}.png"
    plot_pack_tick(
        symbol=pf_symbol,
        plot_label=plot_label,
        underlying=underlying,
        frame=chosen["frame"],
        prints=prints,
        sims=chosen["sims"],
        source=source,
        path=png,
        filter_name=chosen["filter"],
    )
    episodes = fade_episode_table_tick(chosen["frame"], trades)
    loo = leave_one_out_markout(chosen["frame"])
    split = chronological_split_stats(chosen["frame"])
    baseline = next((a for a in chosen["arms"] if a["policy"] == "A_baseline_join"), None)
    harvest = []
    for a in chosen["arms"]:
        row = dict(a)
        if baseline is not None:
            row["vs_baseline_usd"] = float(a["final_equity_usd"]) - float(
                baseline["final_equity_usd"]
            )
        harvest.append(row)
    fgh = {
        a["policy"]: a
        for a in chosen["arms"]
        if a["policy"] in ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory")
    }
    grid = (
        run_knob_grid_tick(bars, trades, prints, underlying=underlying)
        if run_grid
        else None
    )
    slim = [{k: v for k, v in b.items() if k not in ("frame", "sims")} for b in bakeoff]
    span_h = (trades[-1].ts - trades[0].ts) / 3600.0
    return {
        "symbol": plot_label,
        "pf_symbol": pf_symbol,
        "underlying": underlying,
        "source": source,
        "tape_source": tape_src,
        "clock": f"{DECISION_S:g}s_trade_bars",
        "fill_model": "aggressor_trade_through",
        "filter": chosen["filter"],
        "t0": datetime.fromtimestamp(trades[0].ts, timezone.utc).isoformat(),
        "t1": datetime.fromtimestamp(trades[-1].ts, timezone.utc).isoformat(),
        "n_bars": len(bars),
        "n_trades": len(trades),
        "span_hours": span_h,
        "n_prints": len(prints),
        "liq_meta": liq_meta,
        "n_cascade": chosen["n_cascade"],
        "n_fade": chosen["n_fade"],
        "n_late_cascade": chosen.get("n_late_cascade"),
        "n_two_way": chosen["n_two_way"],
        "n_episodes": chosen["n_episodes"],
        "overlay_coverage": chosen["overlay_coverage"],
        "armed_coverage": chosen["armed_coverage"],
        "fade_markout_next_bps": chosen["fade_markout_next_bps"],
        "cascade_markout_next_bps": chosen["cascade_markout_next_bps"],
        "leave_one_out": loo,
        "chronological_split": split,
        "fade_episodes": episodes,
        "png": str(png.relative_to(REPO)),
        "arms": harvest,
        "fgh_bakeoff": fgh,
        "winner": chosen["winner"],
        "knob_grid": grid,
        "bakeoff": slim,
        "markout_vs_equity_note": (
            "Signal next-decision markout ≠ fill. Paper fills require correct "
            "aggressor trade-through of the resting quote on the PF tape. "
            "Fill-conditional markouts are +1s/+5s/+30s from subsequent trades."
        ),
        "legacy_kline_note": (
            "Supersedes UM 1m kline + candle wick-proxy bake-off. Do not compare "
            "absolute equity dollars 1:1 across clocks (hours of ticks ≠ 7d of 1m)."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", default="PF_XBTUSD,PF_ETHUSD")
    p.add_argument(
        "--trade-pages",
        type=int,
        default=DEFAULT_TRADE_PAGES,
        help=f"Kraken history pages (~100 trades each; default {DEFAULT_TRADE_PAGES}).",
    )
    p.add_argument(
        "--jsonl",
        default=str(OUT / "um_force_orders_sample.jsonl"),
        help="Optional UM !forceOrder@arr JSONL cache (used when non-empty).",
    )
    p.add_argument(
        "--filter",
        default=RECOMMENDED_FILTER,
        choices=tuple(default_sparse_presets()),
    )
    p.add_argument("--no-grid", action="store_true")
    p.add_argument("--refresh-cache", action="store_true")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    reports = [
        run_symbol(
            sym,
            trade_pages=max(20, int(args.trade_pages)),
            jsonl=Path(args.jsonl),
            plot_filter=args.filter,
            run_grid=not args.no_grid,
            refresh_cache=bool(args.refresh_cache),
        )
        for sym in symbols
    ]

    by_sym: dict[str, Any] = {}
    for s in reports:
        arms = {a["policy"]: a for a in s.get("arms") or []}
        base = arms.get("A_baseline_join") or {}
        base_eq = float(base.get("final_equity_usd") or 0.0)
        fgh_rank = []
        for pol in (
            "E_fade_join",
            "D_fade_stink_only",
            "F_episode_hold",
            "G_late_cascade_join",
            "H_cascade_inventory",
        ):
            a = arms.get(pol) or {}
            vs = float(a.get("final_equity_usd") or 0.0) - base_eq
            fgh_rank.append(
                {
                    "policy": pol,
                    "vs_baseline_usd": vs,
                    "fill_mo_1s_bps": a.get("fill_conditional_markout_1s_bps"),
                    "fill_mo_5s_bps": a.get("fill_conditional_markout_5s_bps"),
                    "fill_mo_30s_bps": a.get("fill_conditional_markout_30s_bps"),
                    "n_fade_fills": a.get("n_fade_fills"),
                    "n_late_cascade_fills": a.get("n_late_cascade_fills"),
                    "final_equity_usd": a.get("final_equity_usd"),
                }
            )
        fgh_rank.sort(key=lambda r: float(r["vs_baseline_usd"]), reverse=True)
        best = fgh_rank[0] if fgh_rank else None
        grid = s.get("knob_grid") or {}
        train_sel = grid.get("train_selected")
        rejected = None
        if train_sel and int(train_sel.get("train_n_fade") or 0) == 0:
            rejected = {
                "reason": "train_n_fade==0 (fragile inventory-path pick)",
                "raw": {
                    "train_policy": train_sel.get("train_policy"),
                    "quantile": train_sel.get("quantile"),
                    "holdout_equity_usd": train_sel.get("holdout_equity_usd"),
                    "holdout_fill_mo_5s_bps": train_sel.get("holdout_fill_mo_5s_bps"),
                    "train_n_fade": train_sel.get("train_n_fade"),
                },
            }
            train_sel = None
        f_arm = arms.get("F_episode_hold") or {}
        g_arm = arms.get("G_late_cascade_join") or {}
        h_arm = arms.get("H_cascade_inventory") or {}
        by_sym[s["symbol"]] = {
            "full_sample_winner": (best or {}).get("policy"),
            "fgh_rank": fgh_rank,
            "best_vs_baseline": best,
            "train_selected": train_sel,
            "train_selected_rejected": rejected,
            "g_h_vs_f": {
                "F": f_arm.get("final_equity_usd"),
                "G": g_arm.get("final_equity_usd"),
                "H": h_arm.get("final_equity_usd"),
                "G_beats_F": float(g_arm.get("final_equity_usd") or -1e9)
                > float(f_arm.get("final_equity_usd") or -1e9),
                "H_beats_F": float(h_arm.get("final_equity_usd") or -1e9)
                > float(f_arm.get("final_equity_usd") or -1e9),
            },
            "source": s.get("source"),
            "span_hours": s.get("span_hours"),
            "liq_meta": s.get("liq_meta"),
        }

    votes: dict[str, int] = {}
    prior = "E_fade_join"
    for info in by_sym.values():
        best = info.get("best_vs_baseline") or {}
        pol = best.get("policy")
        vs = float(best.get("vs_baseline_usd") or 0.0)
        # Only count harvest arms that beat baseline; otherwise keep research prior.
        if pol and vs > 0.0:
            votes[pol] = votes.get(pol, 0) + 1
    if votes:
        voted = max(votes, key=votes.get)
        reason = f"full-sample vs-A votes {votes}"
    else:
        voted = prior
        reason = (
            f"no harvest arm beat A on tick tape; keep research prior {prior} "
            "(re-validate when UM forceOrder archive exists)"
        )
    g_beats = any(info.get("g_h_vs_f", {}).get("G_beats_F") for info in by_sym.values())
    h_beats = any(info.get("g_h_vs_f", {}).get("H_beats_F") for info in by_sym.values())
    # Keep E_fade_join as research prior until multi-day UM forceOrder clears G/H.
    # Tick re-validation may surface H/G on short ETH windows — do not promote.
    if voted in ("G_late_cascade_join", "H_cascade_inventory") or g_beats or h_beats:
        rec_policy = prior
        reason += (
            f"; voted={voted} but G/H not promoted on tick (G_beats_F={g_beats}, "
            f"H_beats_F={h_beats}); keep {prior}"
        )
    else:
        rec_policy = voted
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live_untouched": True,
        "research_clock": "tick_1s",
        "fill_model": "aggressor_trade_through",
        "recommended_filter": RECOMMENDED_FILTER,
        "recommended_config": {
            "filter": RECOMMENDED_FILTER,
            "policy": rec_policy,
            "policy_reason": reason,
            "late_frac": LATE_CASCADE_FRAC,
            "late_min_age_s": LATE_CASCADE_MIN_AGE_S,
            "hold_s": FADE_HOLD_S,
            "hold_bars": FADE_HOLD_BARS,
            "quantile": 0.90,
            "min_dominance": 0.72,
            "episode_ttl_s": 60.0,
            "cooldown_s": 90.0,
            "exhaustion_lag_s": 8.0,
            "sparse_default_off_live": True,
            "per_symbol": by_sym,
        },
        "policies": list(POLICIES),
        "symbols": reports,
        "inventory": {
            "kraken_pf_history": "used (primary tape)",
            "clickhouse_kraken_eu_trades": (
                "inspected: FF_* + spot only — no PF_XBTUSD/PF_ETHUSD rows"
            ),
            "clickhouse_binance_trades": "empty / no forceOrder events in feed_events",
            "um_force_order_jsonl": str(Path(args.jsonl)),
            "tick_wick_proxy": "used when UM archive sparse (labeled)",
        },
        "note": (
            "Tick-first bake-off on Kraken PF public trades (1s decision clock). "
            "Fills = aggressor trade-through; markouts = +1s/+5s/+30s subsequent trades. "
            "UM allForceOrders REST retired; multi-day forceOrder archive still absent — "
            "when JSONL empty, signal uses tick-window wick-proxy (not 1m candles) plus "
            "real Kraken liquidation prints. LIVE untouched."
        ),
        "kline_path_status": "deprecated_for_research; see run_liq_reversal_tick_equity.py",
    }
    out_json = OUT / "liq_reversal_equity_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tick_json = OUT / "liq_reversal_tick_equity_summary.json"
    tick_json.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out_json), "also": str(tick_json), "recommended": payload["recommended_config"]}, indent=2))
    for s in reports:
        print(
            f"{s['symbol']} ({s['pf_symbol']}): source={s['source']} "
            f"span_h={s['span_hours']:.2f} trades={s['n_trades']} "
            f"fade={s['n_fade']} winner={s['winner']} png={s['png']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
