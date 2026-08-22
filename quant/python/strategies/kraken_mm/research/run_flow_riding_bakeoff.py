#!/usr/bin/env python3
"""Flow-riding MM bakeoff — ride the wave vs block adverse flow (research only).

Arms:
  block_baseline       — LIVE-ish block frame (early_soft + tox shrink)
  ride_flow_trail      — trail WITH fill direction; delay counter-side rejoin
  ride_momentum_lean   — EWMA mid momentum skews quotes in flow direction
  ride_enter_ne_exit   — build tight; exit only outside wider band
  ride_combo           — trail + momentum + enter!=exit
  block_clip_pace      — band cap + trail AWAY (clip_pace block)

Metrics: m5/m30 mean+win_rate, fee_adj_equity, conc_frac, flow_alignment_pct,
markout_5s_aligned/counter.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \
    kraken_mm/research/run_flow_riding_bakeoff.py
  PYTHONPATH=. ... run_flow_riding_bakeoff.py --smoke
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.research.run_liq_reversal_tick_equity import load_or_fetch_trades  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
    tick_ceil,
    tick_floor,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
MIN_SEP_BPS = 12.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_HORIZONS = (5.0, 30.0)
DEFAULT_PAGES = 800

ETH_CLIP_MICRO = 0.004
ETH_SOFT_USD = 58.0
ETH_SOFT_FRAC = 0.6

OUT_DIR = RESEARCH / "out" / "flow_riding"
JSON_OUT = OUT_DIR / "bakeoff_summary.json"
PNG_EQUITY = OUT_DIR / "equity_curves.png"
PNG_MARKOUT = OUT_DIR / "markout_distribution.png"
MD_OUT = OUT_DIR / "FLOW_RIDING.md"

SYMBOL_META = {
    "PF_XBTUSD": {"tick": 1.0, "underlying": "XBT"},
    "PF_ETHUSD": {"tick": 0.1, "underlying": "ETH"},
}

ARMS = (
    "block_baseline",
    "ride_flow_trail",
    "ride_momentum_lean",
    "ride_enter_ne_exit",
    "ride_combo",
    "block_clip_pace",
)


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class FlowRidingArm:
    name: str
    frame: str
    ride_trail: bool = False
    trail_with_flow: bool = True
    trail_bps: float = 4.0
    trail_ttl_s: float = 12.0
    adverse_rejoin_bps: float = 6.0
    momentum_lean: bool = False
    momentum_halflife_s: float = 8.0
    momentum_skew_bps: float = 3.0
    enter_ne_exit: bool = False
    entry_band_bps: float = 5.0
    exit_band_bps: float = 12.0
    band_cap: bool = False
    band_bps: float = 5.0
    band_window_s: float = 15.0
    band_max_mult: float = 1.5
    tox_size: bool = False
    tox_m5_thresh: float = -0.5
    tox_size_mult: float = 0.4
    clip_mult: float = 1.0
    early_soft_frac: float = 0.5
    l0_inv_widen_bps: float = 8.0
    inventory_skew_bps: float = 5.0
    note: str = ""


def build_arms(*, base_clip: float) -> list[FlowRidingArm]:
    lean_mult = 0.5
    return [
        FlowRidingArm(
            name="block_baseline",
            frame="block",
            tox_size=True,
            note="LIVE-ish: early_soft + tox shrink (block frame)",
        ),
        FlowRidingArm(
            name="ride_flow_trail",
            frame="ride",
            ride_trail=True,
            trail_with_flow=True,
            trail_bps=4.5,
            adverse_rejoin_bps=8.0,
            clip_mult=lean_mult,
            early_soft_frac=0.65,
            note="Trail WITH fill direction; delay counter-side rejoin",
        ),
        FlowRidingArm(
            name="ride_momentum_lean",
            frame="ride",
            momentum_lean=True,
            momentum_skew_bps=4.0,
            clip_mult=lean_mult,
            early_soft_frac=0.65,
            note="EWMA mid momentum skews quotes in flow direction",
        ),
        FlowRidingArm(
            name="ride_enter_ne_exit",
            frame="ride",
            enter_ne_exit=True,
            clip_mult=lean_mult,
            early_soft_frac=0.7,
            note="Build tight; exit only outside wider band",
        ),
        FlowRidingArm(
            name="ride_combo",
            frame="ride",
            ride_trail=True,
            trail_with_flow=True,
            momentum_lean=True,
            enter_ne_exit=True,
            clip_mult=lean_mult,
            early_soft_frac=0.7,
            note="Trail + momentum + enter!=exit",
        ),
        FlowRidingArm(
            name="block_clip_pace",
            frame="block",
            band_cap=True,
            ride_trail=True,
            trail_with_flow=False,
            clip_mult=lean_mult,
            note="Band cap + trail AWAY (clip_pace block)",
        ),
    ]


def bars_from_trades(trades: list[Any], step_s: float = 60.0) -> list[Bar]:
    if not trades:
        return []
    buckets: dict[int, list[float]] = {}
    for tr in trades:
        buckets.setdefault(int(tr.ts // step_s), []).append(float(tr.price))
    return [
        Bar(ts=float(k * step_s), high=max(px), low=min(px), close=px[-1])
        for k, px in sorted(buckets.items())
    ]


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(history: list[Bar], reference: float) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def engine_for(arm: FlowRidingArm, *, hard: float, soft: float, max_pos: float, clip: float) -> MarketMakerEngine:
    return MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            max_layers=2,
            maker_fee_bps=MAKER_FEE_BPS,
            fee_buffer_bps=FEE_BUFFER_BPS,
            clip_coin=float(clip),
            max_position_coin=float(max_pos),
            max_net_delta_coin=float(hard),
            soft_net_delta_coin=float(soft),
            soft_net_delta_frac=0.6,
            inventory_skew_bps=float(arm.inventory_skew_bps),
            portfolio_skew_bps=8.0,
            max_book_spread_bps=55.0,
            book_join_buffer_bps=1.5,
            min_layer_sep_bps=MIN_SEP_BPS,
            l0_inv_widen_bps=float(arm.l0_inv_widen_bps),
            early_soft_frac=float(arm.early_soft_frac),
            max_same_side_non_ro=2,
            as_kappa=0.17,
            as_kappa_width=True,
        )
    )


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float | None:
    i = bisect.bisect_right(trade_ts, ts) - 1
    return prices[i] if i >= 0 else None


def _asof_bars(bars: list[Bar], ts: float, n: int) -> list[Bar]:
    times = [b.ts for b in bars]
    end = bisect.bisect_left(times, ts)
    return bars[max(0, end - n) : end]


def concentration_score(fills: list[dict[str, Any]], *, band_bps: float = 5.0, window_s: float = 15.0) -> float:
    if not fills:
        return 0.0
    notion = [float(f["px"]) * float(f["sz"]) for f in fills]
    total = sum(notion) or 1.0
    clustered = 0.0
    for i, f in enumerate(fills):
        t0, t1 = float(f["ts"]) - window_s, float(f["ts"]) + window_s
        mref = float(f["px"])
        peers = sum(
            1
            for g in fills
            if g["side"] == f["side"]
            and t0 <= float(g["ts"]) <= t1
            and abs(float(g["px"]) - mref) / max(mref, 1e-12) * 1e4 <= band_bps
        )
        if peers >= 2:
            clustered += notion[i]
    return clustered / total


def apply_band_cap(
    layers: list[QuoteLayer],
    *,
    recent: deque,
    now: float,
    arm: FlowRidingArm,
    mid: float,
    clip: float,
) -> list[QuoteLayer]:
    if not arm.band_cap or mid <= 0:
        return layers
    cap = max(clip * mid * arm.band_max_mult, clip * mid)
    out: list[QuoteLayer] = []
    for ly in layers:
        used = sum(
            n
            for ts, side, px, n in recent
            if now - ts <= arm.band_window_s
            and side == ly.side
            and abs(px - ly.price) / mid * 1e4 <= arm.band_bps
        )
        room = cap - used
        if room <= 0:
            continue
        max_sz = room / max(ly.price, 1e-12)
        if ly.size <= max_sz + 1e-15:
            out.append(ly)
        else:
            out.append(QuoteLayer(ly.side, ly.price, max_sz, ly.layer, ly.reduce_only))
    return out


def apply_flow_trail(
    layers: list[QuoteLayer],
    *,
    arm: FlowRidingArm,
    last_fill_px: float | None,
    last_fill_side: str | None,
    last_fill_ts: float | None,
    mid: float,
    tick: float,
    now: float,
) -> list[QuoteLayer]:
    if not arm.ride_trail or last_fill_px is None or last_fill_side is None or mid <= 0:
        return layers
    if last_fill_ts is not None and arm.trail_ttl_s > 0 and now - last_fill_ts > arm.trail_ttl_s:
        return layers
    shift = mid * arm.trail_bps * BPS
    adverse = mid * arm.adverse_rejoin_bps * BPS
    out: list[QuoteLayer] = []
    for ly in layers:
        if arm.trail_with_flow:
            flow_dir = 1.0 if last_fill_side == "buy" else -1.0
            if ly.side == last_fill_side:
                new_px = ly.price + flow_dir * shift
            elif ly.side == "buy":
                new_px = ly.price - adverse
            else:
                new_px = ly.price + adverse
        elif ly.side != last_fill_side:
            out.append(ly)
            continue
        elif ly.side == "buy":
            new_px = min(ly.price, last_fill_px - shift)
        else:
            new_px = max(ly.price, last_fill_px + shift)
        if tick:
            new_px = tick_floor(new_px, tick) if ly.side == "buy" else tick_ceil(new_px, tick)
        out.append(QuoteLayer(ly.side, float(new_px), ly.size, ly.layer, ly.reduce_only))
    return out


def apply_momentum_skew(
    layers: list[QuoteLayer],
    *,
    arm: FlowRidingArm,
    momentum_bps: float,
    mid: float,
    tick: float,
) -> list[QuoteLayer]:
    if not arm.momentum_lean or mid <= 0:
        return layers
    skew = max(-arm.momentum_skew_bps, min(arm.momentum_skew_bps, momentum_bps))
    shift = mid * skew * BPS
    out: list[QuoteLayer] = []
    for ly in layers:
        new_px = ly.price + shift
        if tick:
            new_px = tick_floor(new_px, tick) if ly.side == "buy" else tick_ceil(new_px, tick)
        out.append(QuoteLayer(ly.side, float(new_px), ly.size, ly.layer, ly.reduce_only))
    return out


def apply_enter_ne_exit(
    layers: list[QuoteLayer],
    *,
    arm: FlowRidingArm,
    entry_band: dict[str, float | None],
    pos: float,
    mid: float,
) -> list[QuoteLayer]:
    if not arm.enter_ne_exit or mid <= 0:
        return layers
    out: list[QuoteLayer] = []
    for ly in layers:
        if ly.side == "sell" and pos > 0 and entry_band.get("buy"):
            epx = float(entry_band["buy"])
            dist = abs(ly.price - epx) / mid * 1e4
            if dist < arm.exit_band_bps and dist <= arm.entry_band_bps:
                continue
        if ly.side == "buy" and pos < 0 and entry_band.get("sell"):
            epx = float(entry_band["sell"])
            dist = abs(ly.price - epx) / mid * 1e4
            if dist < arm.exit_band_bps and dist <= arm.entry_band_bps:
                continue
        out.append(ly)
    return out


def markout_stats(mo: list[float]) -> dict[str, float | None]:
    if not mo:
        return {"mean": None, "median": None, "win_rate": None, "n": 0}
    return {
        "mean": float(statistics.mean(mo)),
        "median": float(statistics.median(mo)),
        "win_rate": sum(1 for x in mo if x > 0) / len(mo),
        "n": len(mo),
    }


def run_arm(
    arm: FlowRidingArm,
    trades: list[Any],
    bars: list[Bar],
    *,
    symbol: str,
    hard: float,
    soft: float,
    max_pos: float,
    base_clip: float,
) -> dict[str, Any]:
    tick = float(SYMBOL_META[symbol]["tick"])
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_HORIZONS) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    spec = catalog_from_symbols([symbol])[0]
    fee_rate = MAKER_FEE_BPS * BPS
    clip = max(1e-12, base_clip * arm.clip_mult)

    pos = cash = 0.0
    fills: list[dict[str, Any]] = []
    mo5: list[float] = []
    mo30: list[float] = []
    mo5_aligned: list[float] = []
    mo5_counter: list[float] = []
    flow_aligned_n = 0
    eq_ts: list[float] = []
    eq_vals: list[float] = []

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S

    recent_fills: deque = deque()
    last_fill_px = last_fill_side = last_fill_ts = None
    entry_band: dict[str, float | None] = {"buy": None, "sell": None}
    recent_mo5: deque = deque(maxlen=40)
    momentum_bps = 0.0
    last_mid_for_mom: float | None = None
    last_quote_mid = prev_quote_mid = None

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        if last_mid_for_mom and last_mid_for_mom > 0:
            ret_bps = math.log(mid / last_mid_for_mom) * 1e4
            alpha = 1.0 - math.exp(-QUOTE_INTERVAL_S / max(arm.momentum_halflife_s, 0.5))
            momentum_bps = (1 - alpha) * momentum_bps + alpha * ret_bps
        last_mid_for_mom = mid

        if arm.tox_size and recent_mo5 and statistics.mean(recent_mo5) < arm.tox_m5_thresh:
            clip = max(base_clip * arm.clip_mult * arm.tox_size_mult, base_clip * 0.15)

        eng = engine_for(arm, hard=hard, soft=soft, max_pos=max_pos, clip=clip)
        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid and sticky_mid > 0 and abs(mid - sticky_mid) / sticky_mid * 1e4 >= MID_FOLLOW_BPS:
            need = True
        if arm.ride_trail and last_fill_ts and decision_ts - last_fill_ts < arm.trail_ttl_s:
            need = True

        half = max(tick, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)

        intent = eng.compute_quotes(
            spec,
            bid=bid,
            ask=ask,
            spot=mid,
            position_size=pos,
            n_instruments=1,
            portfolio_net_delta=pos,
            equity_coin=EQUITY_USD / mid,
            stink_bid_px=stink_bid,
            stink_ask_px=stink_ask,
        )
        if need:
            layers = list(intent.bids) + list(intent.asks)
            while recent_fills and decision_ts - recent_fills[0][0] > max(arm.band_window_s, 60.0):
                recent_fills.popleft()
            layers = apply_band_cap(layers, recent=recent_fills, now=decision_ts, arm=arm, mid=mid, clip=clip)
            layers = apply_flow_trail(
                layers,
                arm=arm,
                last_fill_px=last_fill_px,
                last_fill_side=last_fill_side,
                last_fill_ts=last_fill_ts,
                mid=mid,
                tick=tick,
                now=decision_ts,
            )
            layers = apply_momentum_skew(layers, arm=arm, momentum_bps=momentum_bps, mid=mid, tick=tick)
            layers = apply_enter_ne_exit(layers, arm=arm, entry_band=entry_band, pos=pos, mid=mid)
            sticky = [] if intent.no_trade or intent.flatten_required else layers
            sticky_mid = mid
            force_requote = False
            if sticky:
                bids = [ly.price for ly in sticky if ly.side == "buy"]
                asks = [ly.price for ly in sticky if ly.side == "sell"]
                prev_quote_mid = last_quote_mid
                b = statistics.mean(bids) if bids else mid
                a = statistics.mean(asks) if asks else mid
                last_quote_mid = 0.5 * (b + a)

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky)
        filled_keys: set[tuple[str, float, int]] = set()

        for tr in trades[i0:i1]:
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (ly.side == "buy" and tr.side == "sell" and tr.price <= ly.price - tick) or (
                    ly.side == "sell" and tr.side == "buy" and tr.price >= ly.price + tick
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                signed_mo = 1.0 if ly.side == "buy" else -1.0
                if ly.side == "buy":
                    cash -= notional + fee
                    pos += ly.size
                    if pos > 0:
                        entry_band["buy"] = ly.price
                else:
                    cash += notional - fee
                    pos -= ly.size
                    if pos < 0:
                        entry_band["sell"] = ly.price
                filled_keys.add(key)
                last_fill_px, last_fill_side, last_fill_ts = ly.price, ly.side, tr.ts
                recent_fills.append((tr.ts, ly.side, ly.price, notional))

                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                p30 = _price_at(tr.ts + 30.0, trade_ts, prices)
                mid_at = _price_at(tr.ts, trade_ts, prices) or mid
                m5v = m30v = None
                if p5:
                    m5v = signed_mo * (p5 - ly.price) / ly.price * 1e4
                    mo5.append(m5v)
                    recent_mo5.append(m5v)
                if p30:
                    m30v = signed_mo * (p30 - ly.price) / ly.price * 1e4
                    mo30.append(m30v)

                mid5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                quote_shift = (last_quote_mid - prev_quote_mid) if last_quote_mid and prev_quote_mid else 0.0
                mid_move = (mid5 - mid_at) if mid5 and mid_at else 0.0
                aligned = quote_shift * mid_move > 0 or (abs(quote_shift) < 1e-12 and abs(mid_move) < 1e-12)
                if aligned:
                    flow_aligned_n += 1
                    if m5v is not None:
                        mo5_aligned.append(m5v)
                elif m5v is not None:
                    mo5_counter.append(m5v)

                fills.append({"ts": tr.ts, "side": ly.side, "px": ly.price, "sz": ly.size, "flow_aligned": aligned})
            pending = rem
            sticky = pending
            eq_ts.append(tr.ts)
            eq_vals.append(cash + pos * tr.price)
            if abs(pos) >= hard - 1e-15:
                sticky = []
                force_requote = True
                break

        if filled_keys:
            force_requote = True
        eq_ts.append(decision_ts)
        eq_vals.append(cash + pos * mid)
        decision_ts += QUOTE_INTERVAL_S

    fee_adj_eq = cash + pos * prices[-1]
    hours = max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0)
    n_fills = len(fills)

    return {
        "arm": arm.name,
        "frame": arm.frame,
        "status": "ok",
        "note": arm.note,
        "symbol": symbol,
        "n_fills": n_fills,
        "fills_per_hour": n_fills / hours,
        "fee_adj_equity": fee_adj_eq,
        "markout_5s": markout_stats(mo5),
        "markout_30s": markout_stats(mo30),
        "markout_5s_aligned": markout_stats(mo5_aligned),
        "markout_5s_counter": markout_stats(mo5_counter),
        "flow_alignment_pct": 100.0 * flow_aligned_n / n_fills if n_fills else 0.0,
        "conc_frac": concentration_score(fills),
        "equity_curve": {"ts": eq_ts[:: max(1, len(eq_ts) // 80)], "values": eq_vals[:: max(1, len(eq_vals) // 80)]},
        "tape_hours": hours,
    }


def score_arm(r: dict[str, Any]) -> tuple[float, float, float]:
    m5 = float((r.get("markout_5s") or {}).get("mean") or -1e9)
    win = float((r.get("markout_5s") or {}).get("win_rate") or 0.0)
    eq = float(r.get("fee_adj_equity") or -1e18)
    return (m5, win, eq)


def pick_verdict(ranked: list[dict[str, Any]]) -> dict[str, Any]:
    if not ranked:
        return {"verdict": "BLOCKED", "winner": None, "promote": [], "kill": [], "reason": "no ok arms"}
    baseline = next((r for r in ranked if r["arm"] == "block_baseline"), None)
    ride_arms = [r for r in ranked if r.get("frame") == "ride"]
    block_arms = [r for r in ranked if r.get("frame") == "block"]
    best_ride = max(ride_arms, key=score_arm) if ride_arms else None
    best_block = max(block_arms, key=score_arm) if block_arms else None
    winner = ranked[0]

    promote: list[str] = []
    kill: list[str] = []
    b_m5 = float((baseline or {}).get("markout_5s", {}).get("mean") or -999)
    b_win = float((baseline or {}).get("markout_5s", {}).get("win_rate") or 0)
    b_eq = float((baseline or {}).get("fee_adj_equity") or -1e18)

    for r in ranked:
        if r["arm"] == "block_baseline":
            continue
        m5 = float((r.get("markout_5s") or {}).get("mean") or -999)
        win = float((r.get("markout_5s") or {}).get("win_rate") or 0)
        eq = float(r.get("fee_adj_equity") or -1e18)
        if m5 > b_m5 + 0.1 and win >= b_win - 0.02 and eq >= b_eq - 0.3 and r.get("frame") == "ride":
            promote.append(r["arm"])
        elif r.get("frame") == "block" and m5 < b_m5 - 0.2:
            kill.append(r["arm"])

    ride_m5 = float((best_ride.get("markout_5s") or {}).get("mean") or -999) if best_ride else -999
    block_m5 = float((best_block.get("markout_5s") or {}).get("mean") or -999) if best_block else -999
    frame_leader = "ride" if ride_m5 > block_m5 else "block"

    return {
        "winner": winner["arm"],
        "best_ride": best_ride["arm"] if best_ride else None,
        "best_block": best_block["arm"] if best_block else None,
        "frame_leader": frame_leader,
        "verdict": "PROMOTE_RIDE" if promote else ("BASELINE_HOLDS" if winner["arm"] == "block_baseline" else "MIXED"),
        "promote": promote,
        "kill": kill,
        "reason": (
            f"Best: {winner['arm']}. Frame leader: {frame_leader}. "
            "Negative mean markout alone is NOT success — improve m5/m30 mean AND win rate."
        ),
        "paper_trial": promote[0] if promote else (best_ride["arm"] if best_ride else None),
        "live_apply": False,
    }


def plot_equity(by_symbol: dict[str, Any], path: Path) -> None:
    symbols = list(by_symbol.keys())
    fig, axes = plt.subplots(len(symbols), 1, figsize=(12, 4 * len(symbols)), squeeze=False)
    colors = {
        "block_baseline": "#c44",
        "block_clip_pace": "#a66",
        "ride_flow_trail": "#2a8",
        "ride_momentum_lean": "#48c",
        "ride_enter_ne_exit": "#6a4",
        "ride_combo": "#0a8",
    }
    for ax, sym in zip(axes[:, 0], symbols):
        for row in by_symbol[sym].get("arms") or []:
            if row.get("status") != "ok":
                continue
            vals = (row.get("equity_curve") or {}).get("values") or []
            if vals:
                ax.plot(vals, label=row["arm"], color=colors.get(row["arm"], "#333"), lw=1.4)
        ax.set_title(f"{sym} fee-adj equity")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_markout(by_symbol: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for sym, block in by_symbol.items():
        ok = [r for r in block.get("arms") or [] if r.get("status") == "ok"]
        m5 = [float((r.get("markout_5s") or {}).get("mean") or 0) for r in ok]
        win = [100 * float((r.get("markout_5s") or {}).get("win_rate") or 0) for r in ok]
        x = list(range(len(m5)))
        axes[0].bar(x, m5, width=0.35, label=sym, alpha=0.85)
        axes[1].bar(x, win, width=0.35, label=sym, alpha=0.85)
    axes[0].set_xticks(range(len(ARMS)))
    axes[0].set_xticklabels(ARMS, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("m5 mean bps")
    axes[0].set_title("Markout m5 mean")
    axes[0].axhline(0, color="#888", lw=0.7)
    axes[1].set_xticks(range(len(ARMS)))
    axes[1].set_xticklabels(ARMS, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("win %")
    axes[1].set_title("m5 win rate")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_md(payload: dict[str, Any]) -> None:
    d = payload["decision"]
    lines = [
        "# Flow-riding MM bakeoff",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "**Ride** = trail WITH flow, momentum lean, enter!=exit bands.",
        "**Block** = clip_pace cap, trail away, tox shrink.",
        "",
        "> Negative mean markout alone is NOT acceptable. Improve m5/m30 mean AND win rate.",
        "",
        f"**Verdict:** `{d['verdict']}` — {d['reason']}",
        f"- Paper trial: `{d.get('paper_trial')}` | LIVE: **False**",
        "",
    ]
    for sym, block in payload["symbols"].items():
        lines += [
            f"## {sym}",
            "",
            "| Arm | frame | eq | m5 | m30 | win5% | flow_align% | conc | fills |",
            "|-----|-------|---:|---:|----:|------:|------------:|-----:|------:|",
        ]
        for r in block.get("arms") or []:
            if r.get("status") != "ok":
                continue
            m5, m30 = r.get("markout_5s") or {}, r.get("markout_30s") or {}
            lines.append(
                f"| {r['arm']} | {r.get('frame')} | {r.get('fee_adj_equity'):+.3f} | "
                f"{m5.get('mean')} | {m30.get('mean')} | {100*(m5.get('win_rate') or 0):.1f} | "
                f"{r.get('flow_alignment_pct', 0):.1f} | {r.get('conc_frac', 0):.3f} | {r.get('n_fills')} |"
            )
        lines.append("")
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_symbol(symbol: str, *, pages: int, refresh: bool) -> dict[str, Any]:
    print(f"\n=== flow riding {symbol} pages={pages} ===", flush=True)
    trades, src = load_or_fetch_trades(symbol, max_pages=pages, refresh=refresh)
    bars = bars_from_trades(trades)
    mid0 = float(trades[len(trades) // 2].price) if trades else 0.0
    if symbol == "PF_XBTUSD":
        fat = scale_knobs(EQUITY_USD, clip_follows=True)
        hard = float(fat.max_net_delta_coin)
        max_pos = float(fat.max_position_coin)
        soft = hard * 0.6
        base_clip = float(fat.clip_coin)
    else:
        soft = ETH_SOFT_USD / max(mid0, 1e-9)
        hard = soft / ETH_SOFT_FRAC
        max_pos = hard
        base_clip = ETH_CLIP_MICRO

    rows = []
    for arm in build_arms(base_clip=base_clip):
        print(f"  {arm.name}…", flush=True)
        row = run_arm(arm, trades, bars, symbol=symbol, hard=hard, soft=soft, max_pos=max_pos, base_clip=base_clip)
        rows.append(row)
        if row.get("status") == "ok":
            m5 = row.get("markout_5s") or {}
            print(f"    eq={row['fee_adj_equity']:+.4f} m5={m5.get('mean')} win={m5.get('win_rate')}")

    ok = [r for r in rows if r.get("status") == "ok"]
    return {
        "symbol": symbol,
        "tape_src": src,
        "tape_hours": ok[0]["tape_hours"] if ok else 0,
        "arms": rows,
        "ranked": [r["arm"] for r in sorted(ok, key=score_arm, reverse=True)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--symbols", default="PF_ETHUSD,PF_XBTUSD")
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.pages))
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_symbol = {
        sym: run_symbol(sym, pages=pages, refresh=bool(args.refresh_cache))
        for sym in symbols
        if sym in SYMBOL_META
    }

    primary = by_symbol.get("PF_ETHUSD") or next(iter(by_symbol.values()), None)
    ranked_rows = sorted(
        [r for r in (primary or {}).get("arms", []) if r.get("status") == "ok"],
        key=score_arm,
        reverse=True,
    )
    decision = pick_verdict(ranked_rows)
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "live_unchanged": True,
        "pages": pages,
        "symbols": by_symbol,
        "decision": decision,
        "arms": list(ARMS),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    plot_equity(by_symbol, PNG_EQUITY)
    plot_markout(by_symbol, PNG_MARKOUT)
    write_md(payload)
    print("\n=== DECISION ===")
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
