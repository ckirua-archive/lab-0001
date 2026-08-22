#!/usr/bin/env python3
"""Inventory / sizing bakeoff aligned with MORE ORDERS, LESS SIZE.

Compares micro lean clip vs equity-scaled fat clip, early-soft fractions,
soft-band fractions, dense multi-layer, and outer-first inventory hygiene on
cached PF tick tapes (BTC + ETH). Research only — no LIVE / LIVE_EQUITY /
APPLY_LIVE changes. Prefer tick_cache; no ClickHouse MCP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_inventory_sizing_bakeoff.py
  PYTHONPATH=. ... run_inventory_sizing_bakeoff.py --smoke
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
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
EQUITY_CURVE_POINTS = 48
DEFAULT_PAGES = 800

# Soft ETH dual-live shape: clip 0.004, ~$58 soft reservation.
ETH_CLIP_MICRO = 0.004
ETH_CLIP_FAT = 0.008
ETH_SOFT_USD = 58.0
ETH_SOFT_FRAC = 0.6

DENSE_OFFSETS = (0.0, 8.0, 20.0, 40.0, 80.0)
JOIN_OFFSETS: tuple[float, ...] = ()

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "inventory_sizing_bakeoff_summary.json"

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
    early_soft_frac: float
    soft_frac: float
    max_layers: int
    layer_offset_bps: tuple[float, ...]
    inv_outer_first: bool
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-inventory-sizing-bakeoff/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def fetch_ohlc(symbol: str) -> list[Bar]:
    meta = SYMBOL_META[symbol]
    candidates = [symbol]
    if symbol.startswith("PF_"):
        candidates.append("PI_" + symbol[3:])
    errors: list[str] = []
    for candidate in candidates:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/1m"
        )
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
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    # Synthetic bars from trades later if needed.
    _ = errors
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
            Bar(
                ts=float(idx * step_s),
                high=float(max(px)),
                low=float(min(px)),
                close=float(px[-1]),
            )
        )
    return out


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(
    history: list[Bar], reference: float
) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def engine_for(arm: ArmSpec, *, hard: float, soft: float, max_pos: float) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=int(arm.max_layers),
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=float(arm.clip_coin),
        max_position_coin=float(max_pos),
        max_net_delta_coin=float(hard),
        soft_net_delta_coin=float(soft),
        soft_net_delta_frac=float(arm.soft_frac),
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
        early_soft_frac=float(arm.early_soft_frac),
        max_same_side_non_ro=max(2, int(arm.max_layers)),
        inv_outer_first=bool(arm.inv_outer_first),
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


def _sharpe_from_equity(
    eq_ts: list[float], eq_vals: list[float], bar_s: float = EQUITY_BAR_S
) -> dict[str, Any]:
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
    return {
        "sharpe": sharpe,
        "n_bars": len(bars_v),
        "ret_mean": mu,
        "ret_vol": sd,
        "max_dd": max_dd,
        "equity_min": min(bars_v),
        "equity_end": bars_v[-1],
    }


def _downsample_curve(
    eq_ts: list[float], eq_vals: list[float], n: int = EQUITY_CURVE_POINTS
) -> dict[str, list[Any]]:
    if not eq_ts:
        return {"labels": [], "values": [], "ts": []}
    if len(eq_ts) <= n:
        labels = [
            datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M") for t in eq_ts
        ]
        return {"labels": labels, "values": list(eq_vals), "ts": list(eq_ts)}
    idxs = [round(i * (len(eq_ts) - 1) / (n - 1)) for i in range(n)]
    labels: list[str] = []
    values: list[float] = []
    ts_out: list[float] = []
    for i in idxs:
        t = eq_ts[i]
        labels.append(datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M"))
        values.append(float(eq_vals[i]))
        ts_out.append(float(t))
    return {"labels": labels, "values": values, "ts": ts_out}


def run_arm(
    arm: ArmSpec,
    trades: list[Any],
    bars: list[Bar],
    *,
    symbol: str,
    hard: float,
    soft: float,
    max_pos: float,
) -> dict[str, Any]:
    tick = float(SYMBOL_META[symbol]["tick"])
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    soft_band = min(hard, max(0.0, hard * float(arm.soft_frac)))
    # Prefer explicit soft from caller when soft_frac matches default band ratio.
    if abs(float(arm.soft_frac) - (soft / hard if hard > 0 else 0.0)) < 1e-9:
        soft_band = float(soft)

    spec = catalog_from_symbols([symbol])[0]
    eng = engine_for(arm, hard=hard, soft=soft_band, max_pos=max_pos)
    fee_rate = MAKER_FEE_BPS * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    pos = 0.0
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    two_sided = 0
    quote_steps = 0
    band_ok = band_soft = band_hard = 0
    hard_events = 0
    fee_paid = 0.0
    flat_steps = 0

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid is not None and sticky_mid > 0:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            if drift >= MID_FOLLOW_BPS:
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
            sticky = list(intent.bids) + list(intent.asks)
            sticky_mid = mid
            force_requote = False
            if intent.no_trade or intent.flatten_required:
                sticky = []

        quote_steps += 1
        if intent.band == "ok":
            band_ok += 1
        elif intent.band == "soft":
            band_soft += 1
        elif intent.band == "hard":
            band_hard += 1
            hard_events += 1
        if abs(pos) < 0.5 * float(arm.clip_coin):
            flat_steps += 1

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

        for tr in trades[i0:i1]:
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (
                    ly.side == "buy"
                    and tr.side == "sell"
                    and tr.price <= ly.price - tick
                ) or (
                    ly.side == "sell"
                    and tr.side == "buy"
                    and tr.price >= ly.price + tick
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
                else:
                    cash += notional - fee
                    pos -= ly.size
                    signed_mo = -1.0
                filled_keys.add(key)
                filled_any = True
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                if p1 is not None:
                    mo1.append(signed_mo * (p1 - ly.price) / ly.price * 1e4)
                if p5 is not None:
                    mo5.append(signed_mo * (p5 - ly.price) / ly.price * 1e4)
                fills.append(
                    {
                        "ts": tr.ts,
                        "side": ly.side,
                        "px": ly.price,
                        "sz": ly.size,
                        "layer": ly.layer,
                    }
                )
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
    px_counter = Counter(round(f["px"] / tick) * tick for f in fills)
    unique_fill_px = len(px_counter)
    top_cluster = max(px_counter.values()) if px_counter else 0
    same_price_frac = (top_cluster / n_fills) if n_fills else 0.0
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)
    time_flat = flat_steps / max(1, quote_steps)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    curve = _downsample_curve(eq_ts, eq_vals)

    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "symbol": symbol,
        "clip_coin": arm.clip_coin,
        "early_soft_frac": arm.early_soft_frac,
        "soft_frac": arm.soft_frac,
        "soft_band": soft_band,
        "hard_band": hard,
        "max_layers": arm.max_layers,
        "inv_outer_first": arm.inv_outer_first,
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "fills_per_hour": n_fills
        / max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0),
        "unique_fill_prices": unique_fill_px,
        "same_price_top_frac": same_price_frac,
        "notional_traded": notional,
        "turnover_usd": notional,
        "max_abs_net": max_abs_net,
        "inv_prog_peak": max_abs_net / soft_band if soft_band > 0 else 0.0,
        "final_net": pos,
        "time_two_sided": time_two_sided,
        "time_flat": time_flat,
        "hard_events": hard_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "final_equity": fee_adj_eq,
        "sharpe": sharpe_stats.get("sharpe"),
        "max_dd": sharpe_stats.get("max_dd"),
        "equity_min": sharpe_stats.get("equity_min"),
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "markout_1s_n": len(mo1),
        "markout_5s_n": len(mo5),
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "equity_curve": curve,
        "tape_start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
    }


def btc_arms(*, fat_clip: float, lean_clip: float) -> list[ArmSpec]:
    return [
        ArmSpec(
            name="A_fat_equity_clip",
            clip_coin=fat_clip,
            early_soft_frac=0.5,
            soft_frac=0.6,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="equity-scaled fat clip (anti-pattern under small-clip preference)",
        ),
        ArmSpec(
            name="B_micro_lean",
            clip_coin=lean_clip,
            early_soft_frac=0.5,
            soft_frac=0.6,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="CLIP_FOLLOWS_EQUITY=0 micro clip; bands still scaled",
        ),
        ArmSpec(
            name="C_micro_soft70",
            clip_coin=lean_clip,
            early_soft_frac=0.70,
            soft_frac=0.6,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="lean clip + later early-soft blank",
        ),
        ArmSpec(
            name="D_micro_soft40",
            clip_coin=lean_clip,
            early_soft_frac=0.40,
            soft_frac=0.6,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="lean clip + earlier soft pressure",
        ),
        ArmSpec(
            name="E_micro_dense",
            clip_coin=lean_clip,
            early_soft_frac=0.5,
            soft_frac=0.6,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            inv_outer_first=False,
            note="lean clip + dense near-touch layers (more orders)",
        ),
        ArmSpec(
            name="F_micro_outer_first",
            clip_coin=lean_clip,
            early_soft_frac=0.5,
            soft_frac=0.6,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            inv_outer_first=True,
            note="dense + outer-first inventory hygiene",
        ),
        ArmSpec(
            name="G_micro_softfrac50",
            clip_coin=lean_clip,
            early_soft_frac=0.5,
            soft_frac=0.5,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="lean clip + tighter soft band (50% of hard)",
        ),
    ]


def eth_arms(*, soft_coin: float) -> list[ArmSpec]:
    soft_frac = ETH_SOFT_FRAC
    return [
        ArmSpec(
            name="A_fat_2x_clip",
            clip_coin=ETH_CLIP_FAT,
            early_soft_frac=0.5,
            soft_frac=soft_frac,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="2x clip fattening (anti-pattern)",
        ),
        ArmSpec(
            name="B_soft_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.5,
            soft_frac=soft_frac,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="dual-live soft ETH shape clip=0.004",
        ),
        ArmSpec(
            name="C_soft70_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.70,
            soft_frac=soft_frac,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="micro + early_soft 0.70",
        ),
        ArmSpec(
            name="D_soft40_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.40,
            soft_frac=soft_frac,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="micro + early_soft 0.40",
        ),
        ArmSpec(
            name="E_dense_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.5,
            soft_frac=soft_frac,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            inv_outer_first=False,
            note="micro + dense layers",
        ),
        ArmSpec(
            name="F_outer_first_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.5,
            soft_frac=soft_frac,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            inv_outer_first=True,
            note="dense + outer-first",
        ),
        ArmSpec(
            name="G_softfrac50_micro",
            clip_coin=ETH_CLIP_MICRO,
            early_soft_frac=0.5,
            soft_frac=0.5,
            max_layers=2,
            layer_offset_bps=JOIN_OFFSETS,
            inv_outer_first=False,
            note="micro + soft=50% hard",
        ),
    ]


def rank_arms(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok = [r for r in rows if r.get("status") == "ok"]

    def score(r: dict[str, Any]) -> tuple[float, float, float]:
        # Prefer: better fee-adj equity, more fills, smaller max|net|
        eq = float(r.get("fee_adj_equity") or -1e18)
        fills = float(r.get("n_fills") or 0.0)
        inv = -float(r.get("max_abs_net") or 0.0)
        return (eq, fills, inv)

    return sorted(ok, key=score, reverse=True)


def prefer_small_clip_verdict(ranked: list[dict[str, Any]]) -> dict[str, Any]:
    if not ranked:
        return {"winner": None, "verdict": "BLOCKED", "reason": "no ok arms"}
    fat_names = {"A_fat_equity_clip", "A_fat_2x_clip"}
    micro = [r for r in ranked if r["arm"] not in fat_names]
    fat = [r for r in ranked if r["arm"] in fat_names]
    winner = micro[0] if micro else ranked[0]
    fat_eq = float(fat[0]["fee_adj_equity"]) if fat else None
    win_eq = float(winner["fee_adj_equity"])
    fills_up = True
    if fat:
        fills_up = int(winner["n_fills"]) >= int(fat[0]["n_fills"]) * 0.9
    notional_down = True
    if fat:
        notional_down = float(winner["notional_traded"]) <= float(
            fat[0]["notional_traded"]
        ) * 1.05
    lean_beats_fat = fat_eq is None or win_eq >= fat_eq - 1e-9
    if lean_beats_fat and float(winner["clip_coin"]) <= (
        float(fat[0]["clip_coin"]) if fat else float(winner["clip_coin"])
    ):
        verdict = "PASS_SMALL_CLIP"
        reason = (
            f"{winner['arm']} wins under small-clip preference "
            f"(eq={win_eq:+.4f}"
            + (f" vs fat {fat_eq:+.4f}" if fat_eq is not None else "")
            + f"; fills={winner['n_fills']})"
        )
    elif lean_beats_fat:
        verdict = "LEAN_OK"
        reason = f"{winner['arm']} best equity among lean arms"
    else:
        verdict = "FAT_WINS_EQ_ONLY"
        reason = (
            "Fat clip has higher fee-adj equity, but principle rejects equity "
            f"fattening; best lean={winner['arm']} eq={win_eq:+.4f}"
        )
    return {
        "winner": winner["arm"],
        "verdict": verdict,
        "reason": reason,
        "fills_competitive": fills_up,
        "notional_not_fatter": notional_down,
        "top3": [r["arm"] for r in ranked[:3]],
    }


def run_symbol(
    symbol: str,
    *,
    pages: int,
    refresh: bool,
) -> dict[str, Any]:
    print(f"\n=== {symbol} pages={pages} ===")
    trades, src = load_or_fetch_trades(symbol, max_pages=pages, refresh=refresh)
    print(f"trades n={len(trades)} src={src}")
    bars = fetch_ohlc(symbol)
    ohlc_src = "kraken_1m"
    if not bars:
        bars = bars_from_trades(trades)
        ohlc_src = "synthetic_from_trades"
    print(f"ohlc n={len(bars)} src={ohlc_src}")

    mid0 = float(trades[len(trades) // 2].price) if trades else 0.0
    if symbol == "PF_XBTUSD":
        fat = scale_knobs(EQUITY_USD, clip_follows=True)
        lean = scale_knobs(EQUITY_USD, clip_follows=False)
        hard = float(fat.max_net_delta_coin)
        max_pos = float(fat.max_position_coin)
        soft = hard * 0.6
        arms = btc_arms(fat_clip=float(fat.clip_coin), lean_clip=float(lean.clip_coin))
        sizing = {
            "equity_usd": EQUITY_USD,
            "fat_clip": float(fat.clip_coin),
            "lean_clip": float(lean.clip_coin),
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
            "mid_ref": mid0,
        }
    else:
        soft = ETH_SOFT_USD / max(mid0, 1e-9)
        hard = soft / ETH_SOFT_FRAC
        max_pos = hard
        arms = eth_arms(soft_coin=soft)
        sizing = {
            "soft_usd_target": ETH_SOFT_USD,
            "micro_clip": ETH_CLIP_MICRO,
            "fat_clip": ETH_CLIP_FAT,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
            "mid_ref": mid0,
        }

    print(
        f"sizing soft={sizing.get('soft'):.6g} hard={sizing.get('hard'):.6g} "
        f"mid≈{mid0:.2f}"
    )
    rows: list[dict[str, Any]] = []
    for arm in arms:
        t_run = time.time()
        print(f"  run {arm.name}…", flush=True)
        row = run_arm(
            arm,
            trades,
            bars,
            symbol=symbol,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
        )
        rows.append(row)
        print(
            f"    fills={row.get('n_fills')} eq={row.get('fee_adj_equity')} "
            f"max|net|={row.get('max_abs_net')} "
            f"elapsed={time.time() - t_run:.1f}s"
        )

    ranked = rank_arms(rows)
    verd = prefer_small_clip_verdict(ranked)
    span_h = (
        (trades[-1].ts - trades[0].ts) / 3600.0 if len(trades) >= 2 else 0.0
    )
    return {
        "symbol": symbol,
        "sizing": sizing,
        "tape": {
            "n_trades": len(trades),
            "source": src,
            "ohlc_source": ohlc_src,
            "span_hours": round(span_h, 3),
            "start": rows[0].get("tape_start") if rows else None,
            "end": rows[0].get("tape_end") if rows else None,
            "pages": pages,
        },
        "arms": {r["arm"]: r for r in rows},
        "ranked": [r["arm"] for r in ranked],
        "verdict": verd,
    }


def prior_research_digest() -> dict[str, Any]:
    """Pull existing on-disk bakeoff means (no recompute)."""
    out: dict[str, Any] = {}
    lean_path = OUT_DIR / "lean_clip_surf_summary.json"
    hyg_path = OUT_DIR / "inventory_hygiene_surf_summary.json"
    early_path = OUT_DIR / "early_soft_lean_tick_summary.json"
    if lean_path.is_file():
        lean = json.loads(lean_path.read_text(encoding="utf-8"))
        means = lean.get("arm_means") or lean.get("means") or {}
        if not means and "window_rows" in lean:
            # Aggregate fee_adj from window_rows
            by: dict[str, list[float]] = {}
            for row in lean["window_rows"]:
                by.setdefault(row["arm"], []).append(float(row["fee_adj_equity"]))
            means = {
                k: {"fee_adj_equity": statistics.mean(v), "n": len(v)}
                for k, v in by.items()
            }
        out["lean_clip_surf"] = {
            "sizing": lean.get("sizing"),
            "means": means,
            "generated_at": lean.get("generated_at"),
        }
    if hyg_path.is_file():
        hyg = json.loads(hyg_path.read_text(encoding="utf-8"))
        by: dict[str, list[dict[str, float]]] = {}
        for row in hyg.get("window_rows") or []:
            by.setdefault(row["arm"], []).append(
                {
                    "fee_adj_equity": float(row["fee_adj_equity"]),
                    "time_flat": float(row.get("time_flat") or 0.0),
                    "max_abs_net": float(row.get("max_abs_net") or 0.0),
                    "n_fills": float(row.get("n_fills") or 0.0),
                }
            )
        means = {
            k: {
                "fee_adj_equity": statistics.mean([x["fee_adj_equity"] for x in v]),
                "time_flat": statistics.mean([x["time_flat"] for x in v]),
                "max_abs_net": statistics.mean([x["max_abs_net"] for x in v]),
                "n_fills": statistics.mean([x["n_fills"] for x in v]),
            }
            for k, v in by.items()
        }
        out["inventory_hygiene_surf"] = {
            "sizing": hyg.get("sizing"),
            "means": means,
            "generated_at": hyg.get("generated_at"),
        }
    if early_path.is_file():
        early = json.loads(early_path.read_text(encoding="utf-8"))
        out["early_soft_lean_tick"] = {
            "baseline": {
                k: early["baseline"].get(k)
                for k in (
                    "arm",
                    "clip_coin",
                    "n_fills",
                    "fee_adj_equity",
                    "max_abs_net",
                    "notional_traded",
                    "markout_5s_mean",
                )
            },
            "candidate": {
                k: early["candidate"].get(k)
                for k in (
                    "arm",
                    "clip_coin",
                    "n_fills",
                    "fee_adj_equity",
                    "max_abs_net",
                    "notional_traded",
                    "markout_5s_mean",
                )
            },
            "verdict": early.get("verdict"),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument(
        "--symbols",
        default="PF_XBTUSD,PF_ETHUSD",
        help="Comma-separated PF symbols",
    )
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.pages))
    symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]

    by_symbol: dict[str, Any] = {}
    for sym in symbols:
        if sym not in SYMBOL_META:
            print(f"skip unknown {sym}")
            continue
        by_symbol[sym] = run_symbol(
            sym, pages=pages, refresh=bool(args.refresh_cache)
        )

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "principle": "MORE_ORDERS_LESS_SIZE",
        "live_unchanged": True,
        "clickhouse_mcp": False,
        "symbols": by_symbol,
        "prior_research": prior_research_digest(),
        "model_catalog": [
            {
                "name": "portfolio_skew",
                "where": "strategy/portfolio.py + engine inventory_skew/portfolio_skew",
                "idea": "Capacity-normalized reservation skew from name + portfolio net",
            },
            {
                "name": "as_gamma_kappa",
                "where": "strategy/as_quote.py",
                "idea": "AS reservation + optional κ intensity half-spread (κ≈0.17/bp)",
            },
            {
                "name": "lean_clip_surf",
                "where": "live_equity.scale_knobs clip_follows=False + dense layers",
                "idea": "Keep micro clip; grow soft/hard with equity for more layers",
            },
            {
                "name": "shared_risk_bands",
                "where": "strategy/shared_risk.py (default OFF)",
                "idea": "USD soft/hard account bands across BTC+ETH; soft-tier capacity",
            },
            {
                "name": "inventory_hygiene",
                "where": "INV_OUTER_FIRST / toxic withdraw / mid-follow",
                "idea": "Prefer flat; drop outer layers first; withdraw on toxic inv",
            },
            {
                "name": "eth_inventory_carry",
                "where": "research/run_eth_inventory_carry.py",
                "idea": "Basis z-score carry targets on PF/FF with soft/hard clamps",
            },
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nwrote {JSON_OUT}")
    for sym, block in by_symbol.items():
        v = block.get("verdict") or {}
        print(f"{sym}: {v.get('verdict')} winner={v.get('winner')} — {v.get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
