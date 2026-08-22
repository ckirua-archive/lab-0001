#!/usr/bin/env python3
"""Micro-range anti-concentration bakeoff (research only — LIVE untouched).

Arms falsify the user thesis that adverse comes from full-size micro-join:
  A_baseline_join_as   — current join_as full micro-join (fat-ish clip)
  B_clip_schedule      — half clip + max notional / 5bps band / 15s
  C_flow_trail         — after fill, shift quotes away from filled price
  D_enter_ne_exit      — blank exit side in the entry micro-band
  E_passive_ladder     — multi-level size spread (dense offsets)
  F_tox_gated_size     — shrink clip when rolling m5 bad / intensity up

Metrics: maker m5/m30, win rate, fee-adj PnL, fill rate, inv roughness,
concentration score (notional in tight price bands).

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_micro_range_tox_bakeoff.py
  PYTHONPATH=. ... run_micro_range_tox_bakeoff.py --smoke
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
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
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    load_or_fetch_trades,
)
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0, 30.0)
EQUITY_BAR_S = 60.0
EQUITY_CURVE_POINTS = 48
DEFAULT_PAGES = 800

ETH_CLIP_MICRO = 0.004
ETH_SOFT_USD = 58.0
ETH_SOFT_FRAC = 0.6

DENSE_OFFSETS = (0.0, 8.0, 20.0, 40.0, 80.0)
JOIN_OFFSETS: tuple[float, ...] = ()

OUT_DIR = RESEARCH / "out" / "micro_range_tox"
JSON_OUT = OUT_DIR / "bakeoff_summary.json"
PNG_OUT = OUT_DIR / "bakeoff_equity.png"
MD_OUT = OUT_DIR / "MICRO_RANGE_TOX.md"

SYMBOL_META = {
    "PF_XBTUSD": {"tick": 1.0, "size_decimals": 4, "underlying": "XBT"},
    "PF_ETHUSD": {"tick": 0.1, "size_decimals": 3, "underlying": "ETH"},
}


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    clip_coin: float
    max_layers: int
    layer_offset_bps: tuple[float, ...]
    # policy flags
    band_cap: bool  # max size per price band / window window
    band_bps: float
    band_window_s: float
    band_max_mult: float  # max notional = clip*mid*mult per band window
    flow_trail: bool
    trail_bps: float
    enter_ne_exit: bool
    exit_band_bps: float
    tox_size: bool
    tox_window_s: float
    tox_m5_thresh: float
    tox_size_mult: float
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-micro-range-tox/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def fetch_ohlc(symbol: str) -> list[Bar]:
    candidates = [symbol]
    if symbol.startswith("PF_"):
        candidates.append("PI_" + symbol[3:])
    for candidate in candidates:
        url = f"https://futures.kraken.com/api/charts/v1/trade/{candidate}/1m"
        try:
            payload = _http_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            out: list[Bar] = []
            for row in rows or []:
                try:
                    ts = float(row.get("time") or 0)
                    if ts > 10_000_000_000:
                        ts /= 1000.0
                    bar = Bar(
                        ts=ts,
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if bar.high >= bar.low > 0 and bar.close > 0:
                    out.append(bar)
            if out:
                return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return []


def bars_from_trades(trades: list[Any], step_s: float = 60.0) -> list[Bar]:
    if not trades:
        return []
    buckets: dict[int, list[float]] = {}
    for tr in trades:
        buckets.setdefault(int(tr.ts // step_s), []).append(float(tr.price))
    out: list[Bar] = []
    for idx in sorted(buckets):
        px = buckets[idx]
        out.append(
            Bar(ts=float(idx * step_s), high=float(max(px)), low=float(min(px)), close=float(px[-1]))
        )
    return out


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


def engine_for(arm: ArmSpec, *, hard: float, soft: float, max_pos: float, clip: float) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=int(arm.max_layers),
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=float(clip),
        max_position_coin=float(max_pos),
        max_net_delta_coin=float(hard),
        soft_net_delta_coin=float(soft),
        soft_net_delta_frac=0.6,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=tuple(arm.layer_offset_bps),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=0.5,
        max_same_side_non_ro=max(2, int(arm.max_layers)),
        inv_outer_first=False,
        as_gamma=0.1,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float | None:
    i = bisect.bisect_right(trade_ts, ts) - 1
    if i < 0:
        return None
    return prices[i]


def _asof_bars(bars: list[Bar], ts: float, n: int) -> list[Bar]:
    times = [b.ts for b in bars]
    end = bisect.bisect_left(times, ts)
    start = max(0, end - n)
    return bars[start:end]


def _sharpe_from_equity(eq_ts: list[float], eq_vals: list[float], bar_s: float = EQUITY_BAR_S) -> dict[str, Any]:
    if len(eq_ts) < 3:
        return {"sharpe": None, "n_bars": 0, "max_dd": None}
    t0, t1 = eq_ts[0], eq_ts[-1]
    bars_v: list[float] = []
    t = math.ceil(t0 / bar_s) * bar_s
    while t <= t1:
        i = bisect.bisect_right(eq_ts, t) - 1
        if i >= 0:
            bars_v.append(eq_vals[i])
        t += bar_s
    if len(bars_v) < 3:
        return {"sharpe": None, "n_bars": len(bars_v), "max_dd": None}
    rets = [bars_v[i] - bars_v[i - 1] for i in range(1, len(bars_v))]
    mu = statistics.mean(rets)
    sd = statistics.pstdev(rets) if len(rets) > 1 else 0.0
    bars_per_year = (365.25 * 24 * 3600) / bar_s
    sharpe = (mu / sd) * math.sqrt(bars_per_year) if sd > 1e-15 else None
    peak = bars_v[0]
    max_dd = 0.0
    for v in bars_v:
        peak = max(peak, v)
        max_dd = min(max_dd, v - peak)
    return {"sharpe": sharpe, "n_bars": len(bars_v), "max_dd": max_dd, "equity_end": bars_v[-1]}


def _downsample_curve(eq_ts: list[float], eq_vals: list[float], n: int = EQUITY_CURVE_POINTS) -> dict[str, list[Any]]:
    if not eq_ts:
        return {"labels": [], "values": [], "ts": []}
    if len(eq_ts) <= n:
        labels = [datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M") for t in eq_ts]
        return {"labels": labels, "values": list(eq_vals), "ts": list(eq_ts)}
    idxs = [round(i * (len(eq_ts) - 1) / (n - 1)) for i in range(n)]
    labels, values, ts_out = [], [], []
    for i in idxs:
        t = eq_ts[i]
        labels.append(datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M"))
        values.append(float(eq_vals[i]))
        ts_out.append(float(t))
    return {"labels": labels, "values": values, "ts": ts_out}


def concentration_score(fills: list[dict[str, Any]], *, band_bps: float = 5.0, window_s: float = 15.0) -> dict[str, float]:
    """Concentration = share of notional in same-side bands with >=2 fills."""
    if not fills:
        return {"conc_frac": 0.0, "mean_band_notional": 0.0, "mean_peers": 0.0, "n": 0.0}
    notion = [float(f["px"]) * float(f["sz"]) for f in fills]
    total = sum(notion) or 1.0
    clustered = 0.0
    band_sums: list[float] = []
    peer_counts: list[float] = []
    for i, f in enumerate(fills):
        t0, t1 = float(f["ts"]) - window_s, float(f["ts"]) + window_s
        mref = float(f["px"])
        s = 0.0
        peers = 0
        for j, g in enumerate(fills):
            if g["side"] != f["side"]:
                continue
            if not (t0 <= float(g["ts"]) <= t1):
                continue
            if abs(float(g["px"]) - mref) / max(mref, 1e-12) * 1e4 <= band_bps:
                s += notion[j]
                peers += 1
        band_sums.append(s)
        peer_counts.append(float(peers))
        if peers >= 2:
            clustered += notion[i]
    return {
        "conc_frac": clustered / total,
        "mean_band_notional": float(statistics.mean(band_sums)) if band_sums else 0.0,
        "mean_peers": float(statistics.mean(peer_counts)) if peer_counts else 0.0,
        "n": float(len(fills)),
    }


def inv_roughness(path: list[float]) -> float | None:
    if len(path) < 3:
        return None
    diffs = [abs(path[i] - path[i - 1]) for i in range(1, len(path))]
    return float(statistics.mean(diffs))


def apply_band_cap(
    layers: list[QuoteLayer],
    *,
    recent: deque[tuple[float, str, float, float]],  # ts, side, px, notional
    now: float,
    arm: ArmSpec,
    mid: float,
    clip: float,
) -> list[QuoteLayer]:
    if not arm.band_cap or mid <= 0:
        return layers
    cap = max(clip * mid * arm.band_max_mult, clip * mid)
    out: list[QuoteLayer] = []
    for ly in layers:
        used = 0.0
        for ts, side, px, notion in recent:
            if now - ts > arm.band_window_s:
                continue
            if side != ly.side:
                continue
            if abs(px - ly.price) / mid * 1e4 <= arm.band_bps:
                used += notion
        room = cap - used
        if room <= 0:
            continue
        max_sz = room / max(ly.price, 1e-12)
        if ly.size <= max_sz + 1e-15:
            out.append(ly)
        else:
            out.append(
                QuoteLayer(
                    side=ly.side,
                    price=ly.price,
                    size=max_sz,
                    layer=ly.layer,
                    reduce_only=ly.reduce_only,
                )
            )
    return out


def apply_flow_trail(
    layers: list[QuoteLayer],
    *,
    last_fill_px: float | None,
    last_fill_side: str | None,
    mid: float,
    arm: ArmSpec,
    tick: float,
) -> list[QuoteLayer]:
    if not arm.flow_trail or last_fill_px is None or last_fill_side is None or mid <= 0:
        return layers
    shift = mid * arm.trail_bps * BPS
    out: list[QuoteLayer] = []
    for ly in layers:
        # move away from just-filled price on the same side (don't re-join micro-range)
        if ly.side == last_fill_side:
            if ly.side == "buy":
                # filled buy -> trail bid lower
                new_px = min(ly.price, last_fill_px - shift)
            else:
                new_px = max(ly.price, last_fill_px + shift)
            new_px = round(new_px / tick) * tick
            out.append(
                QuoteLayer(
                    side=ly.side,
                    price=float(new_px),
                    size=ly.size,
                    layer=ly.layer,
                    reduce_only=ly.reduce_only,
                )
            )
        else:
            out.append(ly)
    return out


def apply_enter_ne_exit(
    layers: list[QuoteLayer],
    *,
    entry_band: dict[str, float | None],  # side -> px of last build
    pos: float,
    arm: ArmSpec,
    mid: float,
) -> list[QuoteLayer]:
    """Don't unload into the same bps band you just built."""
    if not arm.enter_ne_exit or mid <= 0:
        return layers
    out: list[QuoteLayer] = []
    for ly in layers:
        # selling into long inventory built at entry_band['buy']
        if ly.side == "sell" and pos > 0 and entry_band.get("buy"):
            epx = float(entry_band["buy"])  # type: ignore[arg-type]
            if abs(ly.price - epx) / mid * 1e4 <= arm.exit_band_bps:
                continue  # blank exit in entry band
        if ly.side == "buy" and pos < 0 and entry_band.get("sell"):
            epx = float(entry_band["sell"])  # type: ignore[arg-type]
            if abs(ly.price - epx) / mid * 1e4 <= arm.exit_band_bps:
                continue
        out.append(ly)
    return out


def run_arm(
    arm: ArmSpec,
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
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    soft_band = float(soft)
    spec = catalog_from_symbols([symbol])[0]
    fee_rate = MAKER_FEE_BPS * BPS

    pos = 0.0
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    mo30: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    two_sided = 0
    quote_steps = 0
    fee_paid = 0.0
    hard_events = 0
    band_blocks = 0
    trail_shifts = 0
    exit_blanks = 0
    tox_shrinks = 0

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S

    recent_fills: deque[tuple[float, str, float, float]] = deque()
    last_fill_px: float | None = None
    last_fill_side: str | None = None
    last_fill_ts: float | None = None
    entry_band: dict[str, float | None] = {"buy": None, "sell": None}
    recent_mo5: deque[float] = deque(maxlen=40)

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        # tox-gated clip
        clip = float(arm.clip_coin)
        if arm.tox_size and recent_mo5:
            roll = statistics.mean(recent_mo5)
            # intensity: trades in last tox_window
            i0 = bisect.bisect_left(trade_ts, decision_ts - arm.tox_window_s)
            intensity = (hist_end - i0) / max(arm.tox_window_s, 1e-9)
            if roll < arm.tox_m5_thresh or intensity > 8.0:
                clip = max(clip * arm.tox_size_mult, clip * 0.25)
                tox_shrinks += 1

        eng = engine_for(arm, hard=hard, soft=soft_band, max_pos=max_pos, clip=clip)

        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid is not None and sticky_mid > 0:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            if drift >= MID_FOLLOW_BPS:
                need = True
        # trail forces requote shortly after fill
        if arm.flow_trail and last_fill_ts is not None and decision_ts - last_fill_ts < 8.0:
            need = True

        half = max(tick, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)
        equity_coin = EQUITY_USD / mid

        intent = eng.compute_quotes(
            spec,
            bid=bid,
            ask=ask,
            spot=mid,
            position_size=pos,
            n_instruments=1,
            portfolio_net_delta=pos,
            equity_coin=equity_coin,
            stink_bid_px=stink_bid,
            stink_ask_px=stink_ask,
        )
        if need:
            layers = list(intent.bids) + list(intent.asks)
            before = len(layers)
            layers = apply_band_cap(
                layers, recent=recent_fills, now=decision_ts, arm=arm, mid=mid, clip=clip
            )
            if len(layers) < before:
                band_blocks += before - len(layers)
            before_t = [(ly.side, ly.price) for ly in layers]
            layers = apply_flow_trail(
                layers,
                last_fill_px=last_fill_px,
                last_fill_side=last_fill_side,
                mid=mid,
                arm=arm,
                tick=tick,
            )
            after_t = [(ly.side, ly.price) for ly in layers]
            if before_t != after_t:
                trail_shifts += 1
            before_e = len(layers)
            layers = apply_enter_ne_exit(
                layers, entry_band=entry_band, pos=pos, arm=arm, mid=mid
            )
            if len(layers) < before_e:
                exit_blanks += before_e - len(layers)
            sticky = layers
            sticky_mid = mid
            force_requote = False
            if intent.no_trade or intent.flatten_required:
                sticky = []

        quote_steps += 1
        n_bid = sum(1 for ly in sticky if ly.side == "buy")
        n_ask = sum(1 for ly in sticky if ly.side == "sell")
        if n_bid > 0 and n_ask > 0:
            two_sided += 1

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky)
        filled_keys: set[tuple[str, float, int]] = set()
        filled_any = False

        # prune recent
        while recent_fills and decision_ts - recent_fills[0][0] > max(arm.band_window_s, 60.0):
            recent_fills.popleft()

        for tr in trades[i0:i1]:
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (
                    ly.side == "buy" and tr.side == "sell" and tr.price <= ly.price - tick
                ) or (
                    ly.side == "sell" and tr.side == "buy" and tr.price >= ly.price + tick
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                fee_paid += fee
                if ly.side == "buy":
                    cash -= notional + fee
                    pos += ly.size
                    signed_mo = +1.0
                    if pos > 0:
                        entry_band["buy"] = ly.price
                else:
                    cash += notional - fee
                    pos -= ly.size
                    signed_mo = -1.0
                    if pos < 0:
                        entry_band["sell"] = ly.price
                filled_keys.add(key)
                filled_any = True
                last_fill_px = ly.price
                last_fill_side = ly.side
                last_fill_ts = tr.ts
                recent_fills.append((tr.ts, ly.side, ly.price, notional))
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                p30 = _price_at(tr.ts + 30.0, trade_ts, prices)
                if p1 is not None:
                    mo1.append(signed_mo * (p1 - ly.price) / ly.price * 1e4)
                if p5 is not None:
                    m5v = signed_mo * (p5 - ly.price) / ly.price * 1e4
                    mo5.append(m5v)
                    recent_mo5.append(m5v)
                if p30 is not None:
                    mo30.append(signed_mo * (p30 - ly.price) / ly.price * 1e4)
                fills.append({"ts": tr.ts, "side": ly.side, "px": ly.price, "sz": ly.size, "layer": ly.layer})
            pending = rem
            sticky = pending
            inv_path.append(pos)
            mark = cash + pos * tr.price
            eq_ts.append(tr.ts)
            eq_vals.append(mark)
            if abs(pos) >= hard - 1e-15:
                hard_events += 1
                sticky = []
                force_requote = True
                break

        if filled_any:
            force_requote = True
        inv_path.append(pos)
        mark = cash + pos * mid
        eq_ts.append(decision_ts)
        eq_vals.append(mark)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[-1]
    fee_adj_eq = cash + pos * last_mid
    n_fills = len(fills)
    conc = concentration_score(fills)
    win5 = (sum(1 for x in mo5 if x > 0) / len(mo5)) if mo5 else None
    rough = inv_roughness(inv_path)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    curve = _downsample_curve(eq_ts, eq_vals)
    hours = max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0)

    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "symbol": symbol,
        "clip_coin": arm.clip_coin,
        "max_layers": arm.max_layers,
        "flags": {
            "band_cap": arm.band_cap,
            "flow_trail": arm.flow_trail,
            "enter_ne_exit": arm.enter_ne_exit,
            "tox_size": arm.tox_size,
            "ladder": arm.max_layers >= 4,
        },
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "fills_per_hour": n_fills / hours,
        "notional_traded": sum(float(f["px"]) * float(f["sz"]) for f in fills),
        "max_abs_net": max((abs(x) for x in inv_path), default=0.0),
        "final_net": pos,
        "time_two_sided": two_sided / max(1, quote_steps),
        "hard_events": hard_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "sharpe": sharpe_stats.get("sharpe"),
        "max_dd": sharpe_stats.get("max_dd"),
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "markout_30s_mean": _mean(mo30),
        "markout_5s_n": len(mo5),
        "win5": win5,
        "conc_frac": conc["conc_frac"],
        "mean_band_notional": conc["mean_band_notional"],
        "mean_peers": conc.get("mean_peers"),
        "inv_roughness": rough,
        "band_blocks": band_blocks,
        "trail_shifts": trail_shifts,
        "exit_blanks": exit_blanks,
        "tox_shrinks": tox_shrinks,
        "equity_curve": curve,
        "tape_start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
    }


def build_arms(*, base_clip: float, lean_clip: float) -> list[ArmSpec]:
    return [
        ArmSpec(
            name="A_baseline_join_as",
            clip_coin=base_clip,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            band_cap=False,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=3.0,
            flow_trail=False,
            trail_bps=3.0,
            enter_ne_exit=False,
            exit_band_bps=5.0,
            tox_size=False,
            tox_window_s=15.0,
            tox_m5_thresh=-1.0,
            tox_size_mult=0.4,
            note="baseline: join_as full-size micro-join (LIVE-like)",
        ),
        ArmSpec(
            name="B_clip_schedule",
            clip_coin=lean_clip,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            band_cap=True,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=1.5,
            flow_trail=False,
            trail_bps=3.0,
            enter_ne_exit=False,
            exit_band_bps=5.0,
            tox_size=False,
            tox_window_s=15.0,
            tox_m5_thresh=-1.0,
            tox_size_mult=0.4,
            note="smaller clip + max notional per 5bps/15s band",
        ),
        ArmSpec(
            name="C_flow_trail",
            clip_coin=lean_clip,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            band_cap=False,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=3.0,
            flow_trail=True,
            trail_bps=4.0,
            enter_ne_exit=False,
            exit_band_bps=5.0,
            tox_size=False,
            tox_window_s=15.0,
            tox_m5_thresh=-1.0,
            tox_size_mult=0.4,
            note="after fill, requote away from filled micro-range",
        ),
        ArmSpec(
            name="D_enter_ne_exit",
            clip_coin=lean_clip,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            band_cap=False,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=3.0,
            flow_trail=False,
            trail_bps=3.0,
            enter_ne_exit=True,
            exit_band_bps=5.0,
            tox_size=False,
            tox_window_s=15.0,
            tox_m5_thresh=-1.0,
            tox_size_mult=0.4,
            note="do not unload into same bps band as entry",
        ),
        ArmSpec(
            name="E_passive_ladder",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            band_cap=False,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=3.0,
            flow_trail=False,
            trail_bps=3.0,
            enter_ne_exit=False,
            exit_band_bps=5.0,
            tox_size=False,
            tox_window_s=15.0,
            tox_m5_thresh=-1.0,
            tox_size_mult=0.4,
            note="multi-level ladder spreading size across prices",
        ),
        ArmSpec(
            name="F_tox_gated_size",
            clip_coin=base_clip,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            band_cap=False,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=3.0,
            flow_trail=False,
            trail_bps=3.0,
            enter_ne_exit=False,
            exit_band_bps=5.0,
            tox_size=True,
            tox_window_s=15.0,
            tox_m5_thresh=-0.5,
            tox_size_mult=0.35,
            note="shrink size when rolling m5 bad / intensity up; width unchanged",
        ),
        ArmSpec(
            name="G_combo_trail_band",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            band_cap=True,
            band_bps=5.0,
            band_window_s=15.0,
            band_max_mult=1.5,
            flow_trail=True,
            trail_bps=3.0,
            enter_ne_exit=True,
            exit_band_bps=5.0,
            tox_size=True,
            tox_window_s=15.0,
            tox_m5_thresh=-0.5,
            tox_size_mult=0.4,
            note="combo: ladder + band cap + trail + enter!=exit + tox size",
        ),
    ]


def score_arm(r: dict[str, Any]) -> tuple[float, float, float, float]:
    """Prefer better m5, lower conc, better fee-adj eq, more fills."""
    m5 = float(r.get("markout_5s_mean") if r.get("markout_5s_mean") is not None else -1e9)
    conc = -float(r.get("conc_frac") or 0.0)
    eq = float(r.get("fee_adj_equity") or -1e18)
    fills = float(r.get("n_fills") or 0.0)
    return (m5, conc, eq, fills)


def pick_verdict(ranked: list[dict[str, Any]]) -> dict[str, Any]:
    if not ranked:
        return {"winner": None, "verdict": "BLOCKED", "promote": [], "kill": [], "reason": "no ok arms"}
    baseline = next((r for r in ranked if r["arm"] == "A_baseline_join_as"), None)
    winner = ranked[0]
    promote: list[str] = []
    kill: list[str] = []
    for r in ranked:
        if r["arm"] == "A_baseline_join_as":
            continue
        beats_m5 = (
            baseline is None
            or r.get("markout_5s_mean") is None
            or baseline.get("markout_5s_mean") is None
            or float(r["markout_5s_mean"]) > float(baseline["markout_5s_mean"]) + 0.15
        )
        lower_conc = (
            baseline is None
            or float(r.get("conc_frac") or 0) <= float(baseline.get("conc_frac") or 0) - 0.02
        )
        eq_ok = (
            baseline is None
            or float(r.get("fee_adj_equity") or -1e18)
            >= float(baseline.get("fee_adj_equity") or -1e18) - 0.5
        )
        fills_ok = baseline is None or int(r.get("n_fills") or 0) >= int(baseline.get("n_fills") or 0) * 0.5
        if beats_m5 and lower_conc and eq_ok and fills_ok:
            promote.append(r["arm"])
        elif (not beats_m5) and (not lower_conc):
            kill.append(r["arm"])
    if promote:
        verdict = "PROMOTE_CANDIDATES"
        reason = (
            f"{winner['arm']} tops score; promote for future paper/live: {promote}. "
            "Do NOT apply to LIVE without explicit ask."
        )
    elif baseline and winner["arm"] == "A_baseline_join_as":
        verdict = "BASELINE_HOLDS"
        reason = "No anti-concentration arm clearly beats baseline on m5+conc+eq."
        kill = [r["arm"] for r in ranked if r["arm"] != "A_baseline_join_as"]
    else:
        verdict = "MIXED"
        reason = f"{winner['arm']} wins on score but promote gates not fully met."
    return {
        "winner": winner["arm"],
        "verdict": verdict,
        "promote": promote,
        "kill": kill,
        "reason": reason,
        "live_apply": False,
        "vs_baseline": {
            "winner_m5": winner.get("markout_5s_mean"),
            "baseline_m5": None if baseline is None else baseline.get("markout_5s_mean"),
            "winner_conc": winner.get("conc_frac"),
            "baseline_conc": None if baseline is None else baseline.get("conc_frac"),
            "winner_eq": winner.get("fee_adj_equity"),
            "baseline_eq": None if baseline is None else baseline.get("fee_adj_equity"),
        },
    }


def plot_equity(by_symbol: dict[str, Any], path: Path) -> None:
    symbols = list(by_symbol.keys())
    fig, axes = plt.subplots(len(symbols), 1, figsize=(12, 4 * max(1, len(symbols))), squeeze=False)
    for ax, sym in zip(axes[:, 0], symbols):
        block = by_symbol[sym]
        for row in block.get("arms") or []:
            if row.get("status") != "ok":
                continue
            curve = row.get("equity_curve") or {}
            vals = curve.get("values") or []
            if not vals:
                continue
            ax.plot(vals, label=row["arm"], lw=1.4)
        ax.set_title(f"{sym} fee-adj equity")
        ax.set_ylabel("USD")
        ax.axhline(0, color="#888", lw=0.7)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Micro-range tox bakeoff — equity", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def append_md(payload: dict[str, Any]) -> None:
    md_path = MD_OUT
    lines = [
        "",
        "---",
        "",
        "# Bakeoff results",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        f"**Verdict:** `{payload['decision']['verdict']}` — {payload['decision']['reason']}",
        "",
        f"- Promote (future only): `{payload['decision']['promote']}`",
        f"- Kill: `{payload['decision']['kill']}`",
        f"- LIVE apply: **False**",
        "",
    ]
    for sym, block in payload["symbols"].items():
        lines += [f"## {sym}", "", "| Arm | eq | m5 | m30 | win5 | fills | conc | rough |", "|-----|---:|---:|----:|-----:|------:|-----:|------:|"]
        for r in block.get("ranked") or []:
            row = next(x for x in block["arms"] if x["arm"] == r)
            lines.append(
                f"| {row['arm']} | {row.get('fee_adj_equity'):+.3f} | "
                f"{row.get('markout_5s_mean')} | {row.get('markout_30s_mean')} | "
                f"{row.get('win5')} | {row.get('n_fills')} | {row.get('conc_frac')} | "
                f"{row.get('inv_roughness')} |"
            )
        lines.append("")
    if md_path.is_file():
        existing = md_path.read_text(encoding="utf-8")
        # strip prior bakeoff section if re-run
        if "# Bakeoff results" in existing:
            existing = existing.split("---\n\n# Bakeoff results")[0].rstrip() + "\n"
        md_path.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")
    else:
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPO / "research" / "MICRO_RANGE_TOX.md").write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")


def run_symbol(symbol: str, *, pages: int, refresh: bool) -> dict[str, Any]:
    print(f"\n=== bakeoff {symbol} pages={pages} ===", flush=True)
    trades, src = load_or_fetch_trades(symbol, max_pages=pages, refresh=refresh)
    print(f"trades n={len(trades)} src={src}")
    bars = fetch_ohlc(symbol)
    if not bars:
        bars = bars_from_trades(trades)
    mid0 = float(trades[len(trades) // 2].price) if trades else 0.0
    if symbol == "PF_XBTUSD":
        fat = scale_knobs(EQUITY_USD, clip_follows=True)
        lean = scale_knobs(EQUITY_USD, clip_follows=False)
        hard = float(fat.max_net_delta_coin)
        max_pos = float(fat.max_position_coin)
        soft = hard * 0.6
        base_clip = float(fat.clip_coin)
        lean_clip = float(lean.clip_coin)
    else:
        soft = ETH_SOFT_USD / max(mid0, 1e-9)
        hard = soft / ETH_SOFT_FRAC
        max_pos = hard
        base_clip = ETH_CLIP_MICRO
        lean_clip = ETH_CLIP_MICRO * 0.5

    arms = build_arms(base_clip=base_clip, lean_clip=lean_clip)
    rows: list[dict[str, Any]] = []
    for arm in arms:
        t0 = time.time()
        print(f"  run {arm.name}…", flush=True)
        row = run_arm(
            arm, trades, bars, symbol=symbol, hard=hard, soft=soft, max_pos=max_pos, base_clip=base_clip
        )
        row["runtime_s"] = round(time.time() - t0, 3)
        rows.append(row)
        if row.get("status") == "ok":
            print(
                f"    eq={row['fee_adj_equity']:+.4f} m5={row.get('markout_5s_mean')} "
                f"fills={row['n_fills']} conc={row.get('conc_frac'):.3f}"
            )
        else:
            print(f"    blocked={row.get('blocker')}")

    ok = [r for r in rows if r.get("status") == "ok"]
    ranked = [r["arm"] for r in sorted(ok, key=score_arm, reverse=True)]
    return {
        "symbol": symbol,
        "tape_src": src,
        "sizing": {
            "base_clip": base_clip,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
            "mid_ref": mid0,
        },
        "arms": rows,
        "ranked": ranked,
        "pages": pages,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--symbols", default="PF_XBTUSD,PF_ETHUSD")
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.pages))
    symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_symbol: dict[str, Any] = {}
    for sym in symbols:
        if sym not in SYMBOL_META:
            continue
        by_symbol[sym] = run_symbol(sym, pages=pages, refresh=bool(args.refresh_cache))

    # global decision: merge ranks preferring BTC then ETH agreement
    all_ok: list[dict[str, Any]] = []
    for block in by_symbol.values():
        for r in block.get("arms") or []:
            if r.get("status") == "ok":
                all_ok.append(r)
    # score per arm name averaged
    by_name: dict[str, list[dict[str, Any]]] = {}
    for r in all_ok:
        by_name.setdefault(r["arm"], []).append(r)

    def avg_score(name: str) -> tuple[float, float, float, float]:
        rows = by_name[name]
        m5s = [float(x["markout_5s_mean"]) for x in rows if x.get("markout_5s_mean") is not None]
        concs = [float(x.get("conc_frac") or 0) for x in rows]
        eqs = [float(x.get("fee_adj_equity") or 0) for x in rows]
        fills = [float(x.get("n_fills") or 0) for x in rows]
        return (
            statistics.mean(m5s) if m5s else -1e9,
            -statistics.mean(concs) if concs else 0.0,
            statistics.mean(eqs) if eqs else -1e18,
            statistics.mean(fills) if fills else 0.0,
        )

    # use BTC primary for promote gates if present
    primary = by_symbol.get("PF_XBTUSD") or next(iter(by_symbol.values()), None)
    eth = by_symbol.get("PF_ETHUSD")
    # If BTC tape underfills (<20), prefer ETH for promote gates (still report both).
    if primary:
        btc_fills = max(
            (int(r.get("n_fills") or 0) for r in primary.get("arms") or [] if r.get("status") == "ok"),
            default=0,
        )
        if btc_fills < 20 and eth is not None:
            primary = eth
    ranked_rows = []
    if primary:
        ranked_rows = sorted(
            [r for r in primary["arms"] if r.get("status") == "ok"],
            key=score_arm,
            reverse=True,
        )
    decision = pick_verdict(ranked_rows)
    decision["decision_symbol"] = primary.get("symbol") if primary else None

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "live_unchanged": True,
        "clickhouse_mcp": False,
        "pages": pages,
        "symbols": by_symbol,
        "arm_rank_avg": sorted(by_name.keys(), key=avg_score, reverse=True),
        "decision": decision,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    plot_equity(by_symbol, PNG_OUT)
    append_md(payload)
    print("\n=== DECISION ===")
    print(json.dumps(decision, indent=2))
    print(f"wrote {JSON_OUT}")
    print(f"wrote {PNG_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
