#!/usr/bin/env python3
"""Liquidation-cluster signal + paper equity bake-off (research only).

**Default entrypoint forwards to the tick-first harness**
(``run_liq_reversal_tick_equity.py``). Pass ``--legacy-klines`` to run the old
UM 1m kline + candle wick-proxy simulator (wrong resolution for join_as MM;
kept only for comparison).

Tick path: Kraken PF trade history, aggressor trade-through fills, 1s/5s/30s
markouts from subsequent trades. Real UM forceOrder JSONL / Kraken
``type=liquidation`` when present; otherwise loud tick-window wick-proxy.

LIVE quoting is not touched. Sparse filter default-off for LIVE / shadow.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.strategy.liq_reversal import (  # noqa: E402
    LiqPrint,
    LiqReversalConfig,
    LiqReversalTracker,
    LiqSparseFilterConfig,
    count_regime_episodes,
    default_sparse_presets,
    is_late_cascade,
    parse_binance_force_order,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "research" / "out"
BP = 1e-4
MAKER_FEE_BPS = 2.0
HALF_BPS = 3.0
CLIP_USD = 15.0
UA = {"User-Agent": "kraken-mm-liq-equity/1.0"}

POLICIES = (
    "A_baseline_join",
    "B_cascade_pull",
    "C_fade_onesided",
    "D_fade_stink_only",
    "E_fade_join",
    "F_episode_hold",
    "G_late_cascade_join",
    "H_cascade_inventory",
)
RECOMMENDED_FILTER = "q90_episode"
FADE_HOLD_BARS = 2  # F/G/H: keep fade quote ~2m after arm
FADE_SIZE_MULT = 1.5  # slight size-up on armed fade (D/E/F/G/H)
LATE_CASCADE_FRAC = 0.7  # join fade side once intensity <= peak * frac
LATE_CASCADE_MIN_AGE_S = 8.0
CASCADE_INV_CLIP = 0.5  # H: half-size fade join during full cascade
PLOT_POLICIES = (
    "A_baseline_join",
    "B_cascade_pull",
    "E_fade_join",
    "F_episode_hold",
    "G_late_cascade_join",
    "H_cascade_inventory",
)


@dataclass(frozen=True)
class Bar:
    ts: float
    open: float
    high: float
    low: float
    close: float
    volume: float


def _get_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode())


# Binance UM klines: max 1500 candles per request; paginate for multi-day windows.
KLINE_PAGE = 1500
DEFAULT_BARS = 10_080  # ~7 days of 1m bars


def _bars_from_raw(raw: list[Any]) -> list[Bar]:
    out: list[Bar] = []
    for row in raw:
        out.append(
            Bar(
                ts=float(row[0]) / 1000.0,
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    return out


def fetch_klines(symbol: str, *, interval: str = "1m", limit: int = DEFAULT_BARS) -> list[Bar]:
    """Fetch UM klines, paginating with endTime when ``limit`` > 1500.

    Walks backward from the latest closed bar until ``limit`` bars are collected
    (or the exchange runs out of history). Dedupes by open time and returns
    chronological order.
    """
    want = max(1, int(limit))
    if want <= KLINE_PAGE:
        url = (
            "https://fapi.binance.com/fapi/v1/klines"
            f"?symbol={symbol}&interval={interval}&limit={want}"
        )
        return _bars_from_raw(_get_json(url))

    # Walk backward from the latest closed bar until ``limit`` bars are collected
    # (or the exchange runs out of history). Dedupes by open time and returns
    # chronological order.
    by_ts: dict[float, Bar] = {}
    end_ms: int | None = None
    pages = 0
    max_pages = (want // KLINE_PAGE) + 3
    while len(by_ts) < want and pages < max_pages:
        chunk = min(KLINE_PAGE, max(want - len(by_ts) + 50, 1))
        chunk = min(KLINE_PAGE, chunk)
        url = (
            "https://fapi.binance.com/fapi/v1/klines"
            f"?symbol={symbol}&interval={interval}&limit={chunk}"
        )
        if end_ms is not None:
            url += f"&endTime={end_ms}"
        raw = _get_json(url)
        pages += 1
        if not raw:
            break
        bars = _bars_from_raw(raw)
        for b in bars:
            by_ts[b.ts] = b
        oldest_open_ms = int(raw[0][0])
        next_end = oldest_open_ms - 1
        if end_ms is not None and next_end >= end_ms:
            break  # no progress
        end_ms = next_end
        if len(raw) < chunk:
            break

    ordered = [by_ts[t] for t in sorted(by_ts)]
    if len(ordered) > want:
        ordered = ordered[-want:]
    return ordered


def load_force_order_jsonl(path: Path) -> list[LiqPrint]:
    if not path.is_file():
        return []
    out: list[LiqPrint] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = row.get("event") if isinstance(row, dict) else row
        out.extend(parse_binance_force_order(event, source="um"))
    return out


def wick_proxy_prints(bars: list[Bar], *, symbol: str, underlying: str) -> list[LiqPrint]:
    """Place small SELL/BUY clusters on bars with a large same-side wick."""
    prints: list[LiqPrint] = []
    for i, bar in enumerate(bars):
        mid = 0.5 * (bar.high + bar.low)
        if mid <= 0:
            continue
        body_hi = max(bar.open, bar.close)
        body_lo = min(bar.open, bar.close)
        lower_bps = max(0.0, (body_lo - bar.low) / mid / BP)
        upper_bps = max(0.0, (bar.high - body_hi) / mid / BP)
        vol_usd = max(0.0, bar.volume * mid)
        for side, wick_bps, px in (
            ("sell", lower_bps, bar.low),
            ("buy", upper_bps, bar.high),
        ):
            if wick_bps < 8.0 or vol_usd <= 0:
                continue
            # Keep wick-volume scale so the sparse tail gate can see variance.
            # (The old 400k cap flattened almost every BTC/ETH 1m wick.)
            notional = vol_usd * min(0.25, wick_bps / 40.0)
            if notional < 8_000:
                continue
            n = 3 if wick_bps < 20 else 5
            chunk = notional / n
            for k in range(n):
                ts = bar.ts + 1.0 + k * 8.0
                qty = chunk / px
                prints.append(
                    LiqPrint(
                        ts=ts,
                        symbol=symbol,
                        underlying=underlying,
                        side=side,
                        price=px * (1.0 + (0.0001 * k if side == "buy" else -0.0001 * k)),
                        qty=qty,
                        notional=chunk,
                        source="wick_proxy",
                        event_id=f"wp-{symbol}-{i}-{side}-{k}",
                    )
                )
    return prints


def tracker_cfg(
    underlying: str, *, sparse: LiqSparseFilterConfig | None = None
) -> LiqReversalConfig:
    return LiqReversalConfig(
        enabled=True,
        window_s=45.0,
        min_count=3,
        min_notional_btc_usd=20_000.0 if underlying == "XBT" else 75_000.0,
        min_notional_eth_usd=12_000.0,
        two_way_frac=0.35,
        ttl_s=90.0,
        exhaustion_lag_s=8.0,
        through_bps=18.0,
        min_stink_bps=4.0,
        max_stink_bps=80.0,
        sparse=sparse or LiqSparseFilterConfig(enabled=False),
    )


def evaluate_series(
    bars: list[Bar],
    prints: list[LiqPrint],
    *,
    underlying: str,
    sparse: LiqSparseFilterConfig | None = None,
    late_frac: float = LATE_CASCADE_FRAC,
    late_min_age_s: float = LATE_CASCADE_MIN_AGE_S,
    exhaustion_lag_s: float | None = None,
) -> pd.DataFrame:
    cfg = tracker_cfg(underlying, sparse=sparse)
    if exhaustion_lag_s is not None:
        cfg = replace(cfg, exhaustion_lag_s=float(exhaustion_lag_s))
    tracker = LiqReversalTracker(cfg)
    tracker.push_many(p for p in prints if p.underlying == underlying)
    rows: list[dict[str, Any]] = []
    cascade_start: float | None = None
    for bar in bars:
        d = tracker.evaluate(underlying, now=bar.ts + 25.0, mid=bar.close)
        # Range bar is observed after the decision so the current bar cannot
        # leak into the wick-extreme gate (bar is not closed at +25s).
        tracker.observe_range(underlying, bar.ts, bar.high, bar.low)
        c = d.cluster
        intensity = 0.0 if c is None else float(c.intensity)
        peak = 0.0 if c is None else float(c.peak_intensity)
        now_eval = float(bar.ts) + 25.0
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


def _safe_stink(val: object) -> float | None:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        px = float(val)
        return px if px > 0.0 and math.isfinite(px) else None
    except (TypeError, ValueError):
        return None


def _fade_hold_sides(frame: pd.DataFrame, *, hold_bars: int = FADE_HOLD_BARS) -> list[str]:
    """Per-bar fade side to quote under F/G/H hold (causal hold after arm)."""
    out: list[str] = [""] * len(frame)
    hold_left = 0
    hold_side = ""
    for i in range(len(frame)):
        row = frame.iloc[i]
        regime = str(row.regime)
        fade_side = str(row.fade_side)
        late = bool(row.late_cascade) if "late_cascade" in frame.columns else False
        # Arm hold on formal fade, or on late-cascade / cascade-inventory join.
        arm = False
        if regime == "fade" and fade_side in ("buy", "sell"):
            arm = True
        elif late and fade_side in ("buy", "sell"):
            arm = True
        if arm:
            hold_side = fade_side
            hold_left = max(1, int(hold_bars))
        if hold_left > 0 and hold_side:
            out[i] = hold_side
            hold_left -= 1
        else:
            hold_side = ""
    return out


def _quote_plan(
    row: pd.Series,
    *,
    policy: str,
    mid: float,
    hold_side: str = "",
) -> tuple[bool, bool, float, float, float]:
    """Return quote_bid, quote_ask, bid, ask, clip_mult for one bar."""
    bid = mid * (1.0 - HALF_BPS * BP)
    ask = mid * (1.0 + HALF_BPS * BP)
    quote_bid = quote_ask = True
    regime = str(row.regime)
    fade_side = str(row.fade_side)
    stink_bid = _safe_stink(row.stink_bid)
    stink_ask = _safe_stink(row.stink_ask)
    late = bool(getattr(row, "late_cascade", False))

    if policy == "A_baseline_join":
        return True, True, bid, ask, 1.0

    if policy == "B_cascade_pull":
        if regime == "cascade":
            quote_bid = not bool(row.withdraw_bid)
            quote_ask = not bool(row.withdraw_ask)
        return quote_bid, quote_ask, bid, ask, 1.0

    # --- cascade branch ---
    if regime == "cascade":
        # Default: pull swept side (withdraw fade-side knife catch).
        quote_bid = not bool(row.withdraw_bid)
        quote_ask = not bool(row.withdraw_ask)
        if policy == "G_late_cascade_join" and late and fade_side in ("buy", "sell"):
            # Late cascade: join fade side early; keep opposite withdrawn.
            quote_bid = fade_side == "buy"
            quote_ask = fade_side == "sell"
            return quote_bid, quote_ask, bid, ask, FADE_SIZE_MULT
        if policy == "H_cascade_inventory" and fade_side in ("buy", "sell"):
            # Full-cascade inventory: small fade-side join while cascade runs.
            quote_bid = fade_side == "buy"
            quote_ask = fade_side == "sell"
            return quote_bid, quote_ask, bid, ask, CASCADE_INV_CLIP
        return quote_bid, quote_ask, bid, ask, 1.0

    if regime == "two_way":
        return False, False, bid, ask, 1.0

    active_fade = ""
    if policy in ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory") and hold_side in (
        "buy",
        "sell",
    ):
        active_fade = hold_side
    elif regime == "fade" and fade_side in ("buy", "sell"):
        active_fade = fade_side

    if not active_fade:
        return True, True, bid, ask, 1.0

    quote_bid = active_fade == "buy"
    quote_ask = active_fade == "sell"
    clip_mult = (
        FADE_SIZE_MULT
        if policy
        in (
            "D_fade_stink_only",
            "E_fade_join",
            "F_episode_hold",
            "G_late_cascade_join",
            "H_cascade_inventory",
        )
        else 1.0
    )

    if policy == "C_fade_onesided":
        if quote_bid and stink_bid is not None:
            bid = min(bid, stink_bid)
        if quote_ask and stink_ask is not None:
            ask = max(ask, stink_ask)
    elif policy == "D_fade_stink_only":
        if quote_bid:
            if stink_bid is None:
                quote_bid = False
            else:
                bid = stink_bid
        if quote_ask:
            if stink_ask is None:
                quote_ask = False
            else:
                ask = stink_ask
    elif policy in (
        "E_fade_join",
        "F_episode_hold",
        "G_late_cascade_join",
        "H_cascade_inventory",
    ):
        pass
    return quote_bid, quote_ask, bid, ask, clip_mult


def _signed_markout_bps(side: str, entry_px: float, mark_px: float) -> float | None:
    if entry_px <= 0.0 or mark_px <= 0.0 or side not in ("buy", "sell"):
        return None
    raw = (mark_px - entry_px) / entry_px / BP
    return float(raw if side == "buy" else -raw)


def simulate_equity(
    frame: pd.DataFrame,
    *,
    policy: str,
    hold_bars: int = FADE_HOLD_BARS,
) -> dict[str, Any]:
    cash = pos = 0.0
    equity: list[float] = []
    fills = 0
    fade_fills = 0
    late_fills = 0
    fee_paid = 0.0
    n_quote = 0
    fade_pnl = 0.0
    # Fill-conditional markouts (only counted when a paper fill occurs).
    fill_mo_1m: list[float] = []
    fill_mo_open: list[float] = []  # next-bar open ≈ immediate / ~5s proxy on 1m tape
    fill_mo_mid: list[float] = []  # next (o+c)/2 ≈ ~30s proxy on 1m tape
    base_clip = CLIP_USD / max(float(frame["close"].iloc[0]), 1.0)
    hold_policies = ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory")
    hold_sides = (
        _fade_hold_sides(frame, hold_bars=hold_bars)
        if policy in hold_policies
        else [""] * len(frame)
    )
    for i in range(len(frame) - 1):
        row = frame.iloc[i]
        nxt = frame.iloc[i + 1]
        mid = float(row.close)
        quote_bid, quote_ask, bid, ask, clip_mult = _quote_plan(
            row, policy=policy, mid=mid, hold_side=hold_sides[i]
        )
        clip_coin = base_clip * clip_mult
        on_fade = bool(hold_sides[i]) or str(row.regime) == "fade"
        on_late = bool(getattr(row, "late_cascade", False))
        if quote_bid or quote_ask:
            n_quote += 1
        filled_buy = quote_bid and float(nxt.low) <= bid
        filled_sell = quote_ask and float(nxt.high) >= ask
        if filled_buy and filled_sell:
            filled_buy = filled_sell = False
        bar_pnl0 = cash + pos * float(nxt.close)
        fill_side = ""
        fill_px = 0.0
        if filled_buy:
            fee = clip_coin * bid * MAKER_FEE_BPS * BP
            pos += clip_coin
            cash -= clip_coin * bid + fee
            fee_paid += fee
            fills += 1
            fill_side, fill_px = "buy", bid
            if on_fade or (policy in ("G_late_cascade_join", "H_cascade_inventory") and on_late):
                fade_fills += 1
            if on_late:
                late_fills += 1
        if filled_sell:
            fee = clip_coin * ask * MAKER_FEE_BPS * BP
            pos -= clip_coin
            cash += clip_coin * ask - fee
            fee_paid += fee
            fills += 1
            fill_side, fill_px = "sell", ask
            if on_fade or (policy in ("G_late_cascade_join", "H_cascade_inventory") and on_late):
                fade_fills += 1
            if on_late:
                late_fills += 1
        marked = cash + pos * float(nxt.close)
        if on_fade and (filled_buy or filled_sell):
            fade_pnl += marked - bar_pnl0
        if fill_side and fill_px > 0.0:
            mo1 = _signed_markout_bps(fill_side, fill_px, float(nxt.close))
            mo5 = _signed_markout_bps(fill_side, fill_px, float(nxt.open))
            mid_proxy = 0.5 * (float(nxt.open) + float(nxt.close))
            mo30 = _signed_markout_bps(fill_side, fill_px, mid_proxy)
            if mo1 is not None:
                fill_mo_1m.append(mo1)
            if mo5 is not None:
                fill_mo_open.append(mo5)
            if mo30 is not None:
                fill_mo_mid.append(mo30)
        equity.append(marked)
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
        # Signal markout is reported at frame level; these are fill-conditional only.
        "fill_conditional_markout_1m_bps": _mean(fill_mo_1m),
        "fill_conditional_markout_open_proxy_bps": _mean(fill_mo_open),
        "fill_conditional_markout_midbar_proxy_bps": _mean(fill_mo_mid),
        "n_fill_markouts": len(fill_mo_1m),
        "markout_proxy_note": (
            "1m = next-bar close vs fill; open_proxy ≈ immediate/~5s on 1m tape; "
            "midbar_proxy = next (open+close)/2 ≈ ~30s. Not true tick 5s/30s."
        ),
        "equity": eq.tolist(),
        "ts": frame["ts"].iloc[1 : 1 + len(eq)].tolist(),
    }


def next_bar_markout_bps(frame: pd.DataFrame, *, regime: str) -> float | None:
    """Signed next-close markout (bps) on ``regime`` bars. Cheap 1m proxy."""
    vals = fade_markout_series(frame, regime=regime)
    if not vals:
        return None
    return float(np.mean([v["markout_bps"] for v in vals]))


def fade_markout_series(frame: pd.DataFrame, *, regime: str = "fade") -> list[dict[str, Any]]:
    if len(frame) < 2:
        return []
    out: list[dict[str, Any]] = []
    closes = frame["close"].to_numpy(dtype=float)
    for i in range(len(frame) - 1):
        if str(frame["regime"].iloc[i]) != regime:
            continue
        px = float(closes[i])
        if px <= 0:
            continue
        raw = (float(closes[i + 1]) - px) / px / BP
        side = str(frame["fade_side"].iloc[i])
        mo = raw if side == "buy" else -raw
        out.append(
            {
                "i": int(i),
                "ts": float(frame["ts"].iloc[i]),
                "episode_id": int(frame["episode_id"].iloc[i]),
                "fade_side": side,
                "markout_bps": float(mo),
            }
        )
    return out


def leave_one_out_markout(frame: pd.DataFrame) -> dict[str, Any]:
    """Leave-one-fade-out mean next-close markout (bps)."""
    series = fade_markout_series(frame, regime="fade")
    if not series:
        return {"n": 0, "mean_bps": None, "loo_means_bps": [], "min_loo_bps": None, "max_loo_bps": None}
    vals = [s["markout_bps"] for s in series]
    loo: list[dict[str, Any]] = []
    for j, s in enumerate(series):
        rest = [v for k, v in enumerate(vals) if k != j]
        loo.append(
            {
                "drop_episode_id": s["episode_id"],
                "drop_markout_bps": s["markout_bps"],
                "loo_mean_bps": float(np.mean(rest)) if rest else None,
            }
        )
    loo_means = [x["loo_mean_bps"] for x in loo if x["loo_mean_bps"] is not None]
    return {
        "n": len(series),
        "mean_bps": float(np.mean(vals)),
        "loo_means_bps": loo,
        "min_loo_bps": float(min(loo_means)) if loo_means else None,
        "max_loo_bps": float(max(loo_means)) if loo_means else None,
    }


def fade_episode_table(
    frame: pd.DataFrame,
    *,
    policies: tuple[str, ...] = (
        "C_fade_onesided",
        "D_fade_stink_only",
        "E_fade_join",
        "F_episode_hold",
        "G_late_cascade_join",
        "H_cascade_inventory",
    ),
) -> list[dict[str, Any]]:
    """Per-fade diagnostics: markout, fill under each harvest policy, contribution."""
    if len(frame) < 2:
        return []
    hold = _fade_hold_sides(frame)
    base_clip = CLIP_USD / max(float(frame["close"].iloc[0]), 1.0)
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
        dominance = abs(float(row.cluster_score))
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(float(row.ts), timezone.utc).isoformat(),
            "episode_id": int(row.episode_id),
            "regime": str(row.regime),
            "late_cascade": bool(getattr(row, "late_cascade", False)),
            "fade_side": side,
            "notional_usd": float(row.total_notional),
            "dominance": float(dominance),
            "intensity": float(getattr(row, "intensity", 0.0)),
            "peak_intensity": float(getattr(row, "peak_intensity", 0.0)),
            "close": mid,
            "next_close": float(nxt.close),
            "next_open": float(nxt.open),
            "next_low": float(nxt.low),
            "next_high": float(nxt.high),
            "stink_bid": _safe_stink(row.stink_bid),
            "stink_ask": _safe_stink(row.stink_ask),
            "signal_markout_next_bps": float(mo),
            "fills": {},
        }
        for pol in policies:
            qb, qa, bid, ask, mult = _quote_plan(
                row, policy=pol, mid=mid, hold_side=hold[i]
            )
            clip = base_clip * mult
            filled_buy = qb and float(nxt.low) <= bid
            filled_sell = qa and float(nxt.high) >= ask
            if filled_buy and filled_sell:
                filled_buy = filled_sell = False
            filled = bool(filled_buy or filled_sell)
            fill_px = bid if filled_buy else (ask if filled_sell else None)
            fill_side = "buy" if filled_buy else ("sell" if filled_sell else "")
            pnl = None
            fill_mo = {}
            if fill_px is not None and fill_side:
                fee = clip * fill_px * MAKER_FEE_BPS * BP
                if filled_buy:
                    pnl = clip * (float(nxt.close) - fill_px) - fee
                else:
                    pnl = clip * (fill_px - float(nxt.close)) - fee
                fill_mo = {
                    "fill_mo_1m_bps": _signed_markout_bps(
                        fill_side, fill_px, float(nxt.close)
                    ),
                    "fill_mo_open_proxy_bps": _signed_markout_bps(
                        fill_side, fill_px, float(nxt.open)
                    ),
                    "fill_mo_midbar_proxy_bps": _signed_markout_bps(
                        fill_side, fill_px, 0.5 * (float(nxt.open) + float(nxt.close))
                    ),
                }
            entry["fills"][pol] = {
                "filled": filled,
                "fill_px": fill_px,
                "clip_usd": CLIP_USD * mult,
                "pnl_usd": None if pnl is None else float(pnl),
                **fill_mo,
            }
        rows.append(entry)
    return rows


def chronological_split_stats(frame: pd.DataFrame) -> dict[str, Any]:
    """Causal train/holdout split on the first/second half of bars."""
    n = len(frame)
    if n < 40:
        return {"train": None, "holdout": None}
    mid = n // 2
    train = frame.iloc[:mid].reset_index(drop=True)
    hold = frame.iloc[mid:].reset_index(drop=True)
    return {
        "train": {
            "n_bars": len(train),
            **{k: v for k, v in frame_event_stats(train).items()},
        },
        "holdout": {
            "n_bars": len(hold),
            **{k: v for k, v in frame_event_stats(hold).items()},
        },
    }


def frame_event_stats(frame: pd.DataFrame) -> dict[str, Any]:
    n = max(len(frame), 1)
    overlay = frame["regime"].isin(["cascade", "fade"])
    armed = frame["regime"].isin(["cascade", "fade", "two_way"])
    n_late = int(frame["late_cascade"].sum()) if "late_cascade" in frame.columns else 0
    return {
        "n_cascade": int((frame["regime"] == "cascade").sum()),
        "n_fade": int((frame["regime"] == "fade").sum()),
        "n_late_cascade": n_late,
        "n_two_way": int((frame["regime"] == "two_way").sum()),
        "n_episodes": count_regime_episodes(frame["episode_id"].tolist()),
        "overlay_coverage": float(overlay.mean()) if n else 0.0,
        "armed_coverage": float(armed.mean()) if n else 0.0,
        "fade_markout_next_bps": next_bar_markout_bps(frame, regime="fade"),
        "cascade_markout_next_bps": next_bar_markout_bps(frame, regime="cascade"),
        "signal_vs_fill_note": (
            "fade_markout_next_bps is signal next-close (assumes fill at signal close). "
            "Compare to policy fill_conditional_markout_* on actual paper fills."
        ),
    }


def plot_pack(
    *,
    symbol: str,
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
    ax0.plot(ts, frame["close"], color="#222", lw=1.0, label=f"{symbol} close")
    kept_lo: set[int] = set()
    if "episode_id" in frame.columns and int(frame["episode_id"].max() or 0) > 0:
        for _, row in frame.loc[frame["episode_id"] > 0].iterrows():
            kept_lo.add(int(row.ts // 60))
    elif filter_name == "none":
        kept_lo = {int(p.ts // 60) for p in prints}
    sells = [p for p in prints if p.side == "sell" and p.underlying == underlying]
    buys = [p for p in prints if p.side == "buy" and p.underlying == underlying]

    def _split(rows: list[LiqPrint]) -> tuple[list[LiqPrint], list[LiqPrint]]:
        hi = [p for p in rows if int(p.ts // 60) in kept_lo]
        lo = [p for p in rows if int(p.ts // 60) not in kept_lo]
        return hi, lo

    sell_hi, sell_lo = _split(sells)
    buy_hi, buy_lo = _split(buys)
    if sell_lo:
        ax0.scatter(
            pd.to_datetime([p.ts for p in sell_lo], unit="s", utc=True),
            [p.price for p in sell_lo],
            s=8,
            c="#c0392b",
            alpha=0.12,
            label="wick-proxy SELL (noise)",
            zorder=2,
        )
    if buy_lo:
        ax0.scatter(
            pd.to_datetime([p.ts for p in buy_lo], unit="s", utc=True),
            [p.price for p in buy_lo],
            s=8,
            c="#1e8449",
            alpha=0.12,
            label="wick-proxy BUY (noise)",
            zorder=2,
        )
    if sell_hi:
        ax0.scatter(
            pd.to_datetime([p.ts for p in sell_hi], unit="s", utc=True),
            [p.price for p in sell_hi],
            s=np.clip([p.notional / 50_000.0 for p in sell_hi], 18, 90),
            c="#c0392b",
            alpha=0.75,
            label="episode SELL (long wipe)",
            zorder=4,
        )
    if buy_hi:
        ax0.scatter(
            pd.to_datetime([p.ts for p in buy_hi], unit="s", utc=True),
            [p.price for p in buy_hi],
            s=np.clip([p.notional / 50_000.0 for p in buy_hi], 18, 90),
            c="#1e8449",
            alpha=0.75,
            label="episode BUY (short wipe)",
            zorder=4,
        )
    for regime, color in (("cascade", "#f5b7b1"), ("fade", "#d5f5e3"), ("two_way", "#fdebd0")):
        mask = frame["regime"] == regime
        if not mask.any():
            continue
        ax0.fill_between(
            ts, frame["low"].min(), frame["high"].max(), where=mask, color=color, alpha=0.35, linewidth=0
        )
    ax0.set_ylabel("Price (USDT)")
    ax0.set_title(
        f"{symbol} liquidations + cascade/fade | source={source} | filter={filter_name}"
    )
    ax0.legend(loc="upper left", fontsize=8, frameon=False)
    ax0.grid(True, alpha=0.25)

    ax1.bar(ts, frame["sell_notional"], width=pd.Timedelta(minutes=1), color="#c0392b", alpha=0.7, label="SELL notional")
    ax1.bar(ts, -frame["buy_notional"], width=pd.Timedelta(minutes=1), color="#1e8449", alpha=0.7, label="BUY notional")
    ax1b = ax1.twinx()
    ax1b.plot(ts, frame["cluster_score"], color="#1a5276", lw=1.1, label="cluster_score")
    ax1.set_ylabel("Window notional (USD)")
    ax1b.set_ylabel("cluster_score")
    ax1.set_title("45s cluster (signed notional) and reversion score")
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
    plot_sims = [s for s in sims if s["policy"] in PLOT_POLICIES]
    for sim in plot_sims:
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
        "Policy equity | next-bar wick-through | 3 bps join | 2 bps maker | $15 clip"
    )
    ax2.legend(loc="upper left", fontsize=7, frameon=False)
    ax2.grid(True, alpha=0.25)
    ax2.set_xlabel("Time (UTC)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _arm_rows(sims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in s.items() if k not in ("equity", "ts")} for s in sims]


def _sparse_from_knobs(
    *,
    quantile: float = 0.90,
    min_dominance: float = 0.72,
    episode_ttl_s: float = 60.0,
    cooldown_s: float = 90.0,
    require_cascade_first: bool = False,
) -> LiqSparseFilterConfig:
    return LiqSparseFilterConfig(
        enabled=True,
        notional_quantile=float(quantile),
        notional_z=0.0,
        min_baseline=20,
        min_dominance=float(min_dominance),
        min_quiet_lag_s=5.0,
        wick_extreme_bps=0.0,
        episode_gap_s=120.0,
        episode_ttl_s=float(episode_ttl_s),
        cooldown_s=float(cooldown_s),
        require_cascade_first=bool(require_cascade_first),
    )


def run_filter_arm(
    klines: list[Bar],
    prints: list[LiqPrint],
    *,
    underlying: str,
    filter_name: str,
    sparse: LiqSparseFilterConfig,
    late_frac: float = LATE_CASCADE_FRAC,
    late_min_age_s: float = LATE_CASCADE_MIN_AGE_S,
    hold_bars: int = FADE_HOLD_BARS,
    exhaustion_lag_s: float | None = None,
    policies: tuple[str, ...] = POLICIES,
) -> dict[str, Any]:
    frame = evaluate_series(
        klines,
        prints,
        underlying=underlying,
        sparse=sparse,
        late_frac=late_frac,
        late_min_age_s=late_min_age_s,
        exhaustion_lag_s=exhaustion_lag_s,
    )
    sims = [simulate_equity(frame, policy=p, hold_bars=hold_bars) for p in policies]
    ranked = sorted(sims, key=lambda s: s["final_equity_usd"], reverse=True)
    stats = frame_event_stats(frame)
    return {
        "filter": filter_name,
        "n_prints": len(prints),
        "knobs": {
            "late_frac": late_frac,
            "late_min_age_s": late_min_age_s,
            "hold_bars": hold_bars,
            "exhaustion_lag_s": exhaustion_lag_s,
            "quantile": sparse.notional_quantile,
            "min_dominance": sparse.min_dominance,
            "episode_ttl_s": sparse.episode_ttl_s,
            "cooldown_s": sparse.cooldown_s,
        },
        **stats,
        "arms": _arm_rows(ranked),
        "winner": ranked[0]["policy"] if ranked else None,
        "frame": frame,
        "sims": sims,
    }


def _slice_sim_score(sim: dict[str, Any]) -> tuple[float, float]:
    """Rank key: holdout equity first, then fill-conditional 1m markout."""
    eq = float(sim.get("final_equity_usd") or 0.0)
    mo = sim.get("fill_conditional_markout_1m_bps")
    mo_f = float(mo) if mo is not None else -1e9
    return eq, mo_f


def run_knob_grid(
    klines: list[Bar],
    prints: list[LiqPrint],
    *,
    underlying: str,
) -> dict[str, Any]:
    """Small causal grid on train half; score on holdout. No peek into holdout knobs."""
    n = len(klines)
    if n < 80:
        return {"n_combos": 0, "train_winner": None, "holdout": None, "rows": []}
    mid = n // 2
    train_bars = klines[:mid]
    hold_bars_list = klines[mid:]
    # Prints are timestamped; filter by bar range so train cannot see holdout tape.
    t_cut = hold_bars_list[0].ts
    train_prints = [p for p in prints if p.ts < t_cut]
    hold_prints = [p for p in prints if p.ts >= train_bars[0].ts]  # full history ok for tracker warmup? 
    # Strict: only prints with ts in each slice's window are pushed; tracker is rebuilt per slice.
    hold_prints = [p for p in prints if p.ts >= t_cut - 120.0]  # tiny warmup for window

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
                                        "exhaustion_lag_s": lag,
                                        "late_min_age_s": LATE_CASCADE_MIN_AGE_S,
                                    }
                                )
    # Cap grid: take a structured subsample (~48) for runtime.
    step = max(1, len(grid) // 48)
    grid = grid[::step][:48]

    focus = ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory", "E_fade_join")
    rows: list[dict[str, Any]] = []
    for kn in grid:
        sparse = _sparse_from_knobs(
            quantile=kn["quantile"],
            min_dominance=kn["min_dominance"],
            episode_ttl_s=kn["episode_ttl_s"],
            cooldown_s=kn["cooldown_s"],
        )
        train_arm = run_filter_arm(
            train_bars,
            train_prints,
            underlying=underlying,
            filter_name="grid",
            sparse=sparse,
            late_frac=kn["late_frac"],
            late_min_age_s=kn["late_min_age_s"],
            hold_bars=kn["hold_bars"],
            exhaustion_lag_s=kn["exhaustion_lag_s"],
            policies=focus,
        )
        # Best policy on train by equity then fill-conditional markout.
        train_ranked = sorted(
            train_arm["arms"], key=lambda a: _slice_sim_score(a), reverse=True
        )
        best_pol = train_ranked[0]["policy"] if train_ranked else "F_episode_hold"
        hold_arm = run_filter_arm(
            hold_bars_list,
            hold_prints,
            underlying=underlying,
            filter_name="grid",
            sparse=sparse,
            late_frac=kn["late_frac"],
            late_min_age_s=kn["late_min_age_s"],
            hold_bars=kn["hold_bars"],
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
                "train_fill_mo_1m_bps": train_best.get("fill_conditional_markout_1m_bps"),
                "train_n_fade": train_arm.get("n_fade"),
                "train_n_late": train_arm.get("n_late_cascade"),
                "holdout_equity_usd": hold_best.get("final_equity_usd"),
                "holdout_fill_mo_1m_bps": hold_best.get("fill_conditional_markout_1m_bps"),
                "holdout_n_fade_fills": hold_best.get("n_fade_fills"),
                "holdout_n_late_fills": hold_best.get("n_late_cascade_fills"),
                "holdout_n_fade": hold_arm.get("n_fade"),
                "holdout_n_late": hold_arm.get("n_late_cascade"),
                "holdout_fade_fill_rate": (
                    None
                    if not hold_arm.get("n_fade")
                    else float(hold_best.get("n_fade_fills") or 0)
                    / max(int(hold_arm.get("n_fade") or 1), 1)
                ),
            }
        )

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            float(r["holdout_equity_usd"] or -1e9),
            float(r["holdout_fill_mo_1m_bps"] if r["holdout_fill_mo_1m_bps"] is not None else -1e9),
        ),
        reverse=True,
    )
    train_pick = max(
        rows,
        key=lambda r: (
            float(r["train_equity_usd"] or -1e9),
            float(r["train_fill_mo_1m_bps"] if r["train_fill_mo_1m_bps"] is not None else -1e9),
        ),
        default=None,
    )
    # Holdout score of the train-selected knobs (no re-pick on holdout).
    holdout_of_train = None
    if train_pick is not None:
        holdout_of_train = {
            k: train_pick[k]
            for k in train_pick
            if k.startswith("holdout_") or k in ("train_policy",) or k in (
                "quantile",
                "min_dominance",
                "episode_ttl_s",
                "cooldown_s",
                "late_frac",
                "hold_bars",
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


def run_symbol(
    symbol: str,
    *,
    bars: int,
    jsonl: Path,
    plot_filter: str = RECOMMENDED_FILTER,
    run_grid: bool = True,
) -> dict[str, Any]:
    underlying = "XBT" if symbol.startswith("BTC") else "ETH"
    klines = fetch_klines(symbol, limit=bars)
    um = [p for p in load_force_order_jsonl(jsonl) if p.symbol == symbol]
    if um:
        prints = um
        source = f"um_ws:{jsonl.name}"
    else:
        prints = wick_proxy_prints(klines, symbol=symbol, underlying=underlying)
        source = "wick_proxy"
    presets = default_sparse_presets()
    bakeoff = [
        run_filter_arm(
            klines, prints, underlying=underlying, filter_name=name, sparse=cfg
        )
        for name, cfg in presets.items()
    ]
    chosen = next((b for b in bakeoff if b["filter"] == plot_filter), bakeoff[-1])
    png = OUT / f"liq_reversal_equity_{symbol}.png"
    plot_pack(
        symbol=symbol,
        underlying=underlying,
        frame=chosen["frame"],
        prints=prints,
        sims=chosen["sims"],
        source=source,
        path=png,
        filter_name=chosen["filter"],
    )
    episodes = fade_episode_table(chosen["frame"])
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
    # G/H vs F bake-off on recommended filter
    fgh = {
        a["policy"]: a
        for a in chosen["arms"]
        if a["policy"] in ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory")
    }
    grid = run_knob_grid(klines, prints, underlying=underlying) if run_grid else None
    slim = [{k: v for k, v in b.items() if k not in ("frame", "sims")} for b in bakeoff]
    return {
        "symbol": symbol,
        "underlying": underlying,
        "source": source,
        "filter": chosen["filter"],
        "t0": datetime.fromtimestamp(klines[0].ts, timezone.utc).isoformat(),
        "t1": datetime.fromtimestamp(klines[-1].ts, timezone.utc).isoformat(),
        "n_bars": len(klines),
        "n_prints": len(prints),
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
            "Signal next-close markout assumes fill at signal close; paper fills only on "
            "next-bar wick-through at join/stink. Strong positive markout often "
            "means price moved away from the maker quote (anti-correlated fills). "
            "Use fill_conditional_markout_* for filled trades. "
            "open_proxy / midbar_proxy approximate 5s/30s on 1m bars (labeled)."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Default: tick-first research path (PF tape / trade-through / tick markouts).
    if "--legacy-klines" not in argv:
        from kraken_mm.research.run_liq_reversal_tick_equity import main as tick_main

        # Map legacy --bars ≈ minutes of 1m history → rough trade-page budget.
        forwarded: list[str] = []
        skip = False
        for i, tok in enumerate(argv):
            if skip:
                skip = False
                continue
            if tok == "--bars" and i + 1 < len(argv):
                try:
                    bars = max(60, int(argv[i + 1]))
                except ValueError:
                    bars = DEFAULT_BARS
                # ~100 trades/page; busy PF tape ≈ 1–3 pages/min — budget generously.
                pages = max(80, min(1200, bars // 2))
                forwarded.extend(["--trade-pages", str(pages)])
                skip = True
                continue
            forwarded.append(tok)
        print(
            "run_liq_reversal_equity: forwarding to tick harness "
            "(pass --legacy-klines for UM 1m wick-proxy).",
            file=sys.stderr,
        )
        return int(tick_main(forwarded))

    argv = [t for t in argv if t != "--legacy-klines"]
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", default="BTCUSDT,ETHUSDT")
    p.add_argument(
        "--bars",
        type=int,
        default=DEFAULT_BARS,
        help=(
            f"UM 1m kline count (default {DEFAULT_BARS} ≈ 7d). "
            f"Binance caps each request at {KLINE_PAGE}; longer windows paginate."
        ),
    )
    p.add_argument(
        "--jsonl",
        default=str(OUT / "um_force_orders_sample.jsonl"),
    )
    p.add_argument(
        "--filter",
        default=RECOMMENDED_FILTER,
        choices=tuple(default_sparse_presets()),
        help="Filter arm used for the PNG (bake-off always runs all arms).",
    )
    p.add_argument("--no-grid", action="store_true", help="Skip knob grid search.")
    p.add_argument(
        "--legacy-klines",
        action="store_true",
        help="Run deprecated UM 1m kline + candle wick-proxy path.",
    )
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
    reports = [
        run_symbol(
            sym,
            bars=max(60, args.bars),
            jsonl=Path(args.jsonl),
            plot_filter=args.filter,
            run_grid=not args.no_grid,
        )
        for sym in symbols
    ]
    # Recommend from full-sample F/G/H bake-off + train→holdout grid (no LIVE).
    # Prefer policies that beat A on equity with non-worse fill-conditional 1m markout.
    # Do not promote train-selected H/G when train has zero fades (fragile).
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
            fgh_rank.append(
                {
                    "policy": pol,
                    "vs_baseline_usd": float(a.get("final_equity_usd") or 0.0) - base_eq,
                    "fill_mo_1m_bps": a.get("fill_conditional_markout_1m_bps"),
                    "n_fade_fills": a.get("n_fade_fills"),
                    "n_late_cascade_fills": a.get("n_late_cascade_fills"),
                }
            )
        fgh_rank.sort(key=lambda r: r["vs_baseline_usd"], reverse=True)
        grid = s.get("knob_grid") or {}
        sel = grid.get("train_selected") or {}
        train_ok = int(sel.get("train_n_fade") or 0) > 0
        by_sym[s["symbol"]] = {
            "full_sample_winner": s.get("winner"),
            "fgh_rank": fgh_rank,
            "best_vs_baseline": fgh_rank[0] if fgh_rank else None,
            "train_selected": sel if train_ok else None,
            "train_selected_rejected": None
            if train_ok
            else {
                "reason": "train_n_fade==0 (fragile inventory-path pick)",
                "raw": {
                    k: sel.get(k)
                    for k in (
                        "train_policy",
                        "quantile",
                        "holdout_equity_usd",
                        "holdout_fill_mo_1m_bps",
                        "train_n_fade",
                    )
                }
                if sel
                else None,
            },
            "g_h_vs_f": {
                "F": (arms.get("F_episode_hold") or {}).get("final_equity_usd"),
                "G": (arms.get("G_late_cascade_join") or {}).get("final_equity_usd"),
                "H": (arms.get("H_cascade_inventory") or {}).get("final_equity_usd"),
                "G_beats_F": float((arms.get("G_late_cascade_join") or {}).get("final_equity_usd") or -1e9)
                > float((arms.get("F_episode_hold") or {}).get("final_equity_usd") or 0.0),
                "H_beats_F": float((arms.get("H_cascade_inventory") or {}).get("final_equity_usd") or -1e9)
                > float((arms.get("F_episode_hold") or {}).get("final_equity_usd") or 0.0),
            },
        }
    # Research/shadow default: keep q90_episode; policy = best full-sample vs A among E/D/F
    # (G/H excluded unless they beat F on both symbols).
    g_beats = all(v["g_h_vs_f"]["G_beats_F"] for v in by_sym.values()) if by_sym else False
    h_beats = all(v["g_h_vs_f"]["H_beats_F"] for v in by_sym.values()) if by_sym else False
    pick_policy = "F_episode_hold"
    pick_reason = "default hold; G/H did not beat F"
    if g_beats:
        pick_policy, pick_reason = "G_late_cascade_join", "G beat F on all symbols"
    elif h_beats:
        pick_policy, pick_reason = "H_cascade_inventory", "H beat F on all symbols"
    else:
        # Per-symbol best among E/D/F; if tie across symbols prefer F then E then D.
        votes: dict[str, int] = {}
        for v in by_sym.values():
            for row in v["fgh_rank"]:
                if row["policy"] in ("E_fade_join", "D_fade_stink_only", "F_episode_hold"):
                    if row["vs_baseline_usd"] > 0:
                        votes[row["policy"]] = votes.get(row["policy"], 0) + 1
                        break
        if votes:
            pick_policy = max(
                votes,
                key=lambda p: (votes[p], {"F_episode_hold": 3, "E_fade_join": 2, "D_fade_stink_only": 1}[p]),
            )
            pick_reason = f"full-sample vs-A votes {votes}; G/H lose to F"
    recommended: dict[str, Any] = {
        "filter": args.filter,
        "policy": pick_policy,
        "policy_reason": pick_reason,
        "late_frac": LATE_CASCADE_FRAC,
        "late_min_age_s": LATE_CASCADE_MIN_AGE_S,
        "hold_bars": FADE_HOLD_BARS,
        "quantile": 0.90,
        "min_dominance": 0.72,
        "episode_ttl_s": 60.0,
        "cooldown_s": 90.0,
        "exhaustion_lag_s": 8.0,
        "sparse_default_off_live": True,
        "per_symbol": by_sym,
        "shadow_env": {
            "KRAKEN_MM_LIQ_REVERSAL_SHADOW": "1",
            "KRAKEN_MM_LIQ_SPARSE": "1",
            "KRAKEN_MM_LIQ_SPARSE_QUANTILE": "0.90",
            "KRAKEN_MM_LIQ_SPARSE_MIN_DOMINANCE": "0.72",
            "KRAKEN_MM_LIQ_SPARSE_EPISODE_TTL_S": "60",
            "KRAKEN_MM_LIQ_SPARSE_COOLDOWN_S": "90",
            "KRAKEN_MM_LIVE_ORDERS": "0",
        },
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live_untouched": True,
        "recommended_filter": args.filter,
        "recommended_config": recommended,
        "sparse_default_off": True,
        "policies": list(POLICIES),
        "note": (
            "UM allForceOrders REST is retired. Charts use cached WS jsonl when present, "
            "otherwise wick-proxy clusters at realized 1m extremes. "
            "Recommended sparse filter: q90_episode. Harvest arms: D=stink-only, "
            "E=fade join L0, F=hold fade quote 2 bars, G=late-cascade join, "
            "H=cascade inventory (half-size). Fill-conditional markout reported "
            "separately from signal next-close. LIVE overlay remains default-off."
        ),
        "force_order_jsonl": str(Path(args.jsonl)),
        "symbols": reports,
    }
    out_json = OUT / "liq_reversal_equity_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({s["symbol"]: s["winner"] for s in reports}, indent=2))
    for s in reports:
        loo = s.get("leave_one_out") or {}
        fgh = s.get("fgh_bakeoff") or {}
        print(
            f"{s['symbol']}: fade_mo={s.get('fade_markout_next_bps')} "
            f"loo_min={loo.get('min_loo_bps')} n_fade={s.get('n_fade')} "
            f"n_late={s.get('n_late_cascade')} winner={s.get('winner')}"
        )
        for pol in ("F_episode_hold", "G_late_cascade_join", "H_cascade_inventory"):
            a = fgh.get(pol) or {}
            print(
                f"  {pol}: eq={a.get('final_equity_usd')} "
                f"fade_fills={a.get('n_fade_fills')} late_fills={a.get('n_late_cascade_fills')} "
                f"fill_mo_1m={a.get('fill_conditional_markout_1m_bps')}"
            )
        grid = s.get("knob_grid") or {}
        sel = grid.get("train_selected")
        if sel:
            print(
                f"  train_selected: pol={sel.get('train_policy')} "
                f"q={sel.get('quantile')} late={sel.get('late_frac')} "
                f"holdout_eq={sel.get('holdout_equity_usd')} "
                f"holdout_fill_mo={sel.get('holdout_fill_mo_1m_bps')} "
                f"train_n_fade={sel.get('train_n_fade')}"
            )
    print("recommended", json.dumps({k: v for k, v in recommended.items() if k != "per_symbol"}, indent=2))
    print("wrote", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
