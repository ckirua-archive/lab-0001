#!/usr/bin/env python3
"""Inventory-hygiene surf bake-off (research only — LIVE untouched).

Philosophy: many small resting orders that *follow mid* as price moves;
prefer flat; being in a trade is optional. On toxicity: withdraw add /
cancel outers / RO flatten — do not quote into the hole.

Arms (fee-on, multi-window OHLC):
  A live_like      — join L0 + wick L1 (current LIVE-like)
  B dense_sticky   — dense lean grid that *stays filled* (no mid-follow)
  C dense_follow   — dense + mid-follow requote + outer-first withdraw
  D dense_toxic    — C + toxic inventory gate (blank add / RO close)
  E strict_flat    — quote two-way only when |net| < early_soft else close-only

Primary metrics: time_flat, time_in_band, max|net|, toxic_fill_rate,
adverse markout, requote churn. Fee-adj equity is secondary.
PASS requires non-negative fee-adj OR clear HYGIENE-ONLY win (labeled).

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_inventory_hygiene_surf_sim.py
  PYTHONPATH=. ... run_inventory_hygiene_surf_sim.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
    inventory_soft_progress,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.inventory_toxicity import (  # noqa: E402
    ToxicInventoryConfig,
    ToxicInventoryGate,
)
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
EARLY_SOFT = 0.5
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
TICK = 1.0
MID_FOLLOW_BPS = 3.0  # cancel/replace when mid moves ≥ this
DENSE_OFFSETS = (0.0, 8.0, 20.0, 40.0, 80.0)

SYMBOLS = ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "inventory_hygiene_surf_summary.json"
PNG_OUT = OUT_DIR / "inventory_hygiene_surf_summary.png"
MD_OUT = RESEARCH / "INVENTORY_HYGIENE_SURF.md"


@dataclass(frozen=True)
class Bar:
    ts: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    clip_coin: float
    max_layers: int
    layer_offset_bps: tuple[float, ...]
    use_wick: bool
    inv_outer_first: bool
    mid_follow: bool
    toxic_gate: bool
    strict_flat: bool
    max_same_side_non_ro: int
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    pos = min(1.0, max(0.0, q)) * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    w = pos - lo
    return ys[lo] * (1.0 - w) + ys[hi] * w


def _request_json(url: str) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-inv-hygiene/1.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.loads(response.read().decode())


def _parse_bars(rows: Iterable[Any]) -> list[Bar]:
    out: list[Bar] = []
    for row in rows:
        try:
            if isinstance(row, dict):
                ts = int(float(row.get("time") or row.get("timestamp") or 0))
                if ts > 10_000_000_000:
                    ts //= 1000
                bar = Bar(
                    ts=ts,
                    open=float(row.get("open") or row.get("o")),
                    high=float(row.get("high") or row.get("h")),
                    low=float(row.get("low") or row.get("l")),
                    close=float(row.get("close") or row.get("c")),
                )
            else:
                ts = int(float(row[0]))
                if ts > 10_000_000_000:
                    ts //= 1000
                bar = Bar(
                    ts=ts,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                )
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if bar.open > 0 and bar.high >= bar.low > 0 and bar.close > 0:
            out.append(bar)
    return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)


def fetch_ohlc(symbol: str, interval: int = 1) -> tuple[list[Bar], str]:
    futures_symbols = [symbol]
    if symbol.startswith("PF_"):
        futures_symbols.append("PI_" + symbol[3:])
    errors: list[str] = []
    for candidate in futures_symbols:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/{int(interval)}m"
        )
        try:
            payload = _request_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            bars = _parse_bars(rows or [])
            if bars:
                return bars, f"kraken_futures:{candidate}"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    if "XBT" in symbol or "BTC" in symbol:
        url = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1"
        payload = _request_json(url)
        result = payload.get("result") or {}
        key = next((name for name in result if name != "last"), None)
        bars = _parse_bars(result.get(key) or [])
        if bars:
            return bars, "kraken_spot:XBTUSD"
    raise RuntimeError(f"no candles for {symbol}; errors={errors}")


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
    bid_px = reference * (1.0 - bid_bps * BPS)
    ask_px = reference * (1.0 + ask_bps * BPS)
    return bid_px, ask_px


def arm_specs(*, lean_clip: float) -> list[ArmSpec]:
    return [
        ArmSpec(
            name="A_live_like",
            clip_coin=lean_clip,
            max_layers=2,
            layer_offset_bps=(),
            use_wick=True,
            inv_outer_first=False,
            mid_follow=True,
            toxic_gate=False,
            strict_flat=False,
            max_same_side_non_ro=2,
            note="LIVE-like join L0 + wick L1",
        ),
        ArmSpec(
            name="B_dense_sticky",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            use_wick=False,
            inv_outer_first=False,
            mid_follow=False,
            toxic_gate=False,
            strict_flat=False,
            max_same_side_non_ro=5,
            note="dense grid stays filled (expected bad hygiene)",
        ),
        ArmSpec(
            name="C_dense_follow",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            use_wick=False,
            inv_outer_first=True,
            mid_follow=True,
            toxic_gate=False,
            strict_flat=False,
            max_same_side_non_ro=5,
            note="dense + mid-follow requote + outer-first",
        ),
        ArmSpec(
            name="D_dense_toxic",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            use_wick=False,
            inv_outer_first=True,
            mid_follow=True,
            toxic_gate=True,
            strict_flat=False,
            max_same_side_non_ro=5,
            note="C + toxic inventory withdraw",
        ),
        ArmSpec(
            name="E_strict_flat",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=DENSE_OFFSETS,
            use_wick=False,
            inv_outer_first=False,
            mid_follow=True,
            toxic_gate=False,
            strict_flat=True,
            max_same_side_non_ro=5,
            note="two-way only below early_soft; else close-only",
        ),
    ]


def engine_for(arm: ArmSpec, *, hard: float, soft: float, max_pos: float) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=arm.max_layers,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=arm.clip_coin,
        max_position_coin=max_pos,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=arm.layer_offset_bps,
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=EARLY_SOFT,
        max_same_side_non_ro=arm.max_same_side_non_ro,
        inv_outer_first=arm.inv_outer_first,
        toxic_inv_withdraw=arm.toxic_gate,
        strict_flat_early_soft=arm.strict_flat,
    )
    return MarketMakerEngine(cfg)


def run_window(
    arm: ArmSpec,
    bars_by: dict[str, list[Bar]],
    symbols: tuple[str, ...],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    fee_bps: float = MAKER_FEE_BPS,
) -> dict[str, Any]:
    specs = {s.symbol: s for s in catalog_from_symbols(list(symbols))}
    eng = engine_for(arm, hard=hard, soft=soft, max_pos=max_pos)
    pos = {n: 0.0 for n in symbols}
    cash = 0.0
    fills: list[dict[str, Any]] = []
    markouts_5s: list[float] = []
    markouts_60s: list[float] = []
    hard_events = 0
    band_ok = band_soft = band_hard = 0
    bars_flat = 0
    bars_total = 0
    requotes = 0
    mid_follow_churn = 0
    toxic_fill_n = 0
    max_abs_net = 0.0
    equity_path: list[float] = []
    fee_rate = float(fee_bps) * BPS
    fee_paid = 0.0

    tox = ToxicInventoryGate(
        ToxicInventoryConfig(
            enabled=arm.toxic_gate,
            adverse_markout_bps=2.0,
            flow_imbalance=0.70,
            soft_pressure_frac=EARLY_SOFT,
            cooldown=5,
        )
    )

    # Sticky resting book for non-mid-follow arms: (side, px, sz, layer)
    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None

    pf = symbols[0]
    pf_bars = bars_by.get(pf) or []
    if len(pf_bars) < WICK_LOOKBACK + 10:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    idx = {n: {b.ts: b for b in (bars_by.get(n) or [])} for n in symbols}
    sorted_ts = {n: sorted(idx[n]) for n in symbols}

    def asof_bar(name: str, ts: int) -> Bar | None:
        times = sorted_ts.get(name) or []
        if not times:
            return None
        if ts in idx[name]:
            return idx[name][ts]
        lo, hi = 0, len(times) - 1
        best = None
        while lo <= hi:
            mid_i = (lo + hi) // 2
            if times[mid_i] <= ts:
                best = times[mid_i]
                lo = mid_i + 1
            else:
                hi = mid_i - 1
        return idx[name][best] if best is not None else None

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_eq(mids: dict[str, float]) -> float:
        return cash + sum(pos[n] * mids.get(n, 0.0) for n in symbols)

    prev_mid: float | None = None
    for i in range(WICK_LOOKBACK + 1, len(pf_bars) - 1):
        bar = pf_bars[i]
        mid = float(bar.close)
        if mid <= 0:
            continue
        half_tick = max(TICK, mid * 2e-4)
        history = pf_bars[i - WICK_LOOKBACK : i]
        stink_bid, stink_ask = (None, None)
        if arm.use_wick:
            stink_bid, stink_ask = wick_levels(history, mid)

        mids: dict[str, float] = {pf: mid}
        for n in symbols[1:]:
            ob = asof_bar(n, bar.ts)
            if ob is not None:
                mids[n] = float(ob.close)

        net = net_delta()
        max_abs_net = max(max_abs_net, abs(net))
        bars_total += 1
        if abs(net) < 1e-12:
            bars_flat += 1
        equity_coin = (EQUITY_USD / mid) if mid > 0 else None
        inv_prog = inventory_soft_progress(net, soft)
        ret_bps = 0.0
        if prev_mid and prev_mid > 0:
            ret_bps = (mid - prev_mid) / prev_mid * 1e4
        tox.on_bar(ret_bps=ret_bps, inv_prog=inv_prog)

        # Mid-follow gate: refresh quotes when mid moved enough (or always
        # when mid_follow and sticky empty / first bar).
        need_requote = True
        if not arm.mid_follow and sticky and sticky_mid is not None:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            need_requote = False  # stay filled — never follow
            _ = drift
        elif arm.mid_follow and sticky_mid is not None:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            need_requote = drift >= MID_FOLLOW_BPS or not sticky
            if need_requote and sticky:
                mid_follow_churn += 1

        intents = []
        if need_requote:
            sticky = []
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    stink_bid_px=stink_bid if n == pf else None,
                    stink_ask_px=stink_ask if n == pf else None,
                    toxic_active=tox.active,
                )
                intents.append((n, m, intent))
                requotes += 1
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
                if n == pf and not intent.no_trade:
                    sticky = list(intent.bids) + list(intent.asks)
                    sticky_mid = mid
        else:
            # Re-evaluate band for metrics without moving prices.
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    toxic_active=tox.active,
                )
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
            # Synthetic intent from sticky for fill sweep on PF.
            from kraken_mm.strategy.engine import QuoteIntent

            syn = QuoteIntent(symbol=pf)
            syn.bids = [ly for ly in sticky if ly.side == "buy"]
            syn.asks = [ly for ly in sticky if ly.side == "sell"]
            intents.append((pf, mid, syn))

        nxt = pf_bars[i + 1]
        for n, m, intent in intents:
            if getattr(intent, "no_trade", False) or getattr(intent, "flatten_required", False):
                continue
            if n != pf:
                continue
            j5 = min(i + 1 + 5, len(pf_bars) - 1)
            j60 = min(i + 1 + 60, len(pf_bars) - 1)
            m5 = pf_bars[j5].close
            m60 = pf_bars[j60].close
            filled_layers: list[QuoteLayer] = []
            for ly in sorted(intent.bids, key=lambda x: -x.price):
                if nxt.low <= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash -= notional + fee
                    pos[n] += ly.size
                    mo5 = (m5 - ly.price) / ly.price * 1e4
                    mo60 = (m60 - ly.price) / ly.price * 1e4
                    fills.append({"ts": nxt.ts, "side": "buy", "px": ly.price, "sz": ly.size, "layer": ly.layer})
                    markouts_5s.append(mo5)
                    markouts_60s.append(mo60)
                    if mo5 < 0:
                        toxic_fill_n += 1
                    tox.on_fill(side="buy", notional=notional, markout_bps=mo5)
                    filled_layers.append(ly)
            for ly in sorted(intent.asks, key=lambda x: x.price):
                if nxt.high >= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash += notional - fee
                    pos[n] -= ly.size
                    mo5 = (ly.price - m5) / ly.price * 1e4
                    mo60 = (ly.price - m60) / ly.price * 1e4
                    fills.append({"ts": nxt.ts, "side": "sell", "px": ly.price, "sz": ly.size, "layer": ly.layer})
                    markouts_5s.append(mo5)
                    markouts_60s.append(mo60)
                    if mo5 < 0:
                        toxic_fill_n += 1
                    tox.on_fill(side="sell", notional=notional, markout_bps=mo5)
                    filled_layers.append(ly)
            if filled_layers and sticky:
                # Remove filled clips from sticky book.
                rem = []
                for ly in sticky:
                    if any(
                        f.side == ly.side
                        and abs(f.price - ly.price) < 1e-9
                        and abs(f.size - ly.size) < 1e-12
                        and f.layer == ly.layer
                        for f in filled_layers
                    ):
                        continue
                    rem.append(ly)
                sticky = rem

        equity_path.append(mark_eq(mids))
        prev_mid = mid

    final_mids = {pf: float(pf_bars[-1].close)}
    for n in symbols[1:]:
        if bars_by.get(n):
            final_mids[n] = float(bars_by[n][-1].close)
    fee_adj_eq = mark_eq(final_mids)
    n_bars = max(1, bars_total)
    time_in_band = band_ok / max(1, band_ok + band_soft + band_hard)
    n_fills = len(fills)
    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "clip_coin": arm.clip_coin,
        "max_layers": arm.max_layers,
        "mid_follow": arm.mid_follow,
        "toxic_gate": arm.toxic_gate,
        "strict_flat": arm.strict_flat,
        "n_bars": n_bars,
        "n_fills": n_fills,
        "fee_adj_equity": fee_adj_eq,
        "fee_paid": fee_paid,
        "max_abs_net": max_abs_net,
        "hard_events": hard_events,
        "time_in_band_ok": time_in_band,
        "time_flat": bars_flat / n_bars,
        "toxic_fill_rate": (toxic_fill_n / n_fills) if n_fills else 0.0,
        "toxic_triggers": tox.triggers,
        "requotes": requotes,
        "mid_follow_churn": mid_follow_churn,
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "markout_5s_mean": _mean(markouts_5s),
        "markout_5s_p50": _pct(markouts_5s, 0.5),
        "markout_60s_mean": _mean(markouts_60s),
        "markout_60s_p50": _pct(markouts_60s, 0.5),
        "equity_end": equity_path[-1] if equity_path else fee_adj_eq,
        "equity_min": min(equity_path) if equity_path else fee_adj_eq,
    }


def split_windows(bars: list[Bar], n_windows: int) -> list[list[Bar]]:
    if n_windows <= 1 or len(bars) < 50:
        return [bars]
    chunk = len(bars) // n_windows
    out = []
    for w in range(n_windows):
        start = w * chunk
        end = (w + 1) * chunk if w < n_windows - 1 else len(bars)
        if end - start >= WICK_LOOKBACK + 20:
            out.append(bars[start:end])
    return out or [bars]


def verdict_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return {"verdict": "FAIL", "winner": None, "reason": "no successful arms", "label": None}
    by_arm: dict[str, list[dict]] = {}
    for r in ok:
        by_arm.setdefault(r["arm"], []).append(r)

    def agg(arm: str) -> dict[str, Any]:
        xs = by_arm[arm]
        return {
            "arm": arm,
            "fee_adj_equity_mean": _mean([float(x["fee_adj_equity"]) for x in xs]),
            "markout_5s_mean": _mean(
                [float(x["markout_5s_mean"]) for x in xs if x.get("markout_5s_mean") is not None]
            ),
            "n_fills_mean": _mean([float(x["n_fills"]) for x in xs]),
            "max_abs_net_mean": _mean([float(x["max_abs_net"]) for x in xs]),
            "hard_events_sum": sum(int(x["hard_events"]) for x in xs),
            "time_in_band_ok_mean": _mean([float(x["time_in_band_ok"]) for x in xs]),
            "time_flat_mean": _mean([float(x["time_flat"]) for x in xs]),
            "toxic_fill_rate_mean": _mean([float(x["toxic_fill_rate"]) for x in xs]),
            "requotes_mean": _mean([float(x["requotes"]) for x in xs]),
            "mid_follow_churn_mean": _mean([float(x["mid_follow_churn"]) for x in xs]),
            "fee_paid_mean": _mean([float(x["fee_paid"]) for x in xs]),
        }

    summary = {a: agg(a) for a in by_arm}
    base = summary.get("A_live_like")
    if base is None:
        return {"verdict": "FAIL", "winner": None, "reason": "missing A_live_like", "arms": summary}

    # Hygiene score: higher time_flat, lower max|net|, lower toxic_fill_rate,
    # not-worse hard, markout not much worse. Fee-adj secondary.
    def hygiene_key(s: dict[str, Any]) -> tuple:
        return (
            float(s["time_flat_mean"] or 0.0),
            -float(s["max_abs_net_mean"] or 1e9),
            -float(s["toxic_fill_rate_mean"] or 1.0),
            -float(s["hard_events_sum"] or 0),
            float(s["markout_5s_mean"] or -1e9),
            float(s["fee_adj_equity_mean"] or -1e9),
        )

    ranked = sorted(summary.values(), key=hygiene_key, reverse=True)
    winner = ranked[0]["arm"]
    w = summary[winner]

    kills: list[str] = []
    for arm, s in summary.items():
        if arm == "A_live_like":
            continue
        if (s["hard_events_sum"] or 0) > (base["hard_events_sum"] or 0) + 2:
            kills.append(f"{arm}:hard_worse")
        if (s["max_abs_net_mean"] or 0) > (base["max_abs_net_mean"] or 0) * 1.5 + 1e-9:
            # sticky dense expected worse — flag but don't auto-kill for B
            if arm != "B_dense_sticky":
                kills.append(f"{arm}:net_blowup")

    hygiene_edge = (
        float(w["time_flat_mean"] or 0) - float(base["time_flat_mean"] or 0),
        float(base["max_abs_net_mean"] or 0) - float(w["max_abs_net_mean"] or 0),
        float(base["toxic_fill_rate_mean"] or 0) - float(w["toxic_fill_rate_mean"] or 0),
    )
    eq = float(w["fee_adj_equity_mean"] or 0.0)
    base_eq = float(base["fee_adj_equity_mean"] or 0.0)
    hard_ok = int(w["hard_events_sum"]) <= int(base["hard_events_sum"]) + 1
    hygiene_better = (
        hygiene_edge[0] > 0.02
        or hygiene_edge[1] > 1e-5
        or hygiene_edge[2] > 0.02
    ) and hard_ok

    if winner == "B_dense_sticky":
        verdict = "FAIL"
        label = None
        reason = (
            "dense sticky (no mid-follow) wins hygiene rank — unexpected; "
            "treat as FAIL / do not promote"
        )
    elif eq >= 0.0 and hygiene_better and winner in (
        "C_dense_follow", "D_dense_toxic", "E_strict_flat"
    ):
        verdict = "PASS"
        label = "EDGE_OR_HYGIENE"
        reason = (
            f"{winner} non-negative fee-adj ({eq:.4f}) with hygiene edge vs "
            f"live_like (d_flat={hygiene_edge[0]:+.3f} d_net={hygiene_edge[1]:+.6g} "
            f"d_tox={hygiene_edge[2]:+.3f})"
        )
    elif hygiene_better and winner in ("C_dense_follow", "D_dense_toxic", "E_strict_flat"):
        # Fee still negative — may only claim HYGIENE-ONLY, never edge PASS.
        if eq > base_eq - 0.5:  # not much worse on fee than baseline
            verdict = "HYGIENE-ONLY"
            label = "HYGIENE-ONLY"
            reason = (
                f"{winner} improves inventory hygiene vs live_like but fee-adj "
                f"still {eq:.4f} (baseline {base_eq:.4f}) — NOT edge; "
                f"do not promote as P&L"
            )
        else:
            verdict = "FAIL"
            label = None
            reason = (
                f"{winner} hygiene better but fee-adj deeply worse "
                f"({eq:.4f} vs {base_eq:.4f}) — refuse even hygiene promote"
            )
    elif winner == "A_live_like":
        verdict = "FAIL"
        label = None
        reason = "no hygiene arm beats live_like on inventory metrics"
    else:
        verdict = "FAIL"
        label = None
        reason = (
            f"winner={winner} eq={eq:.4f} hygiene_better={hygiene_better} "
            f"hard_ok={hard_ok} — insufficient"
        )

    return {
        "verdict": verdict,
        "winner": winner,
        "reason": reason,
        "label": label,
        "kills": kills,
        "hygiene_edge_vs_live": {
            "d_time_flat": hygiene_edge[0],
            "d_max_abs_net": hygiene_edge[1],
            "d_toxic_fill_rate": hygiene_edge[2],
        },
        "arms": summary,
    }


def plot_summary(agg_rows: list[dict[str, Any]], path: Path) -> None:
    if not agg_rows:
        return
    names = [r["arm"] for r in agg_rows]
    flats = [float(r.get("time_flat_mean") or 0.0) for r in agg_rows]
    nets = [float(r.get("max_abs_net_mean") or 0.0) for r in agg_rows]
    tox = [float(r.get("toxic_fill_rate_mean") or 0.0) for r in agg_rows]
    eqs = [float(r.get("fee_adj_equity_mean") or 0.0) for r in agg_rows]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].bar(names, flats, color="#2f4b7c")
    axes[0].set_title("Time flat (mean)")
    axes[1].bar(names, nets, color="#a05195")
    axes[1].set_title("max|net| (mean)")
    axes[2].bar(names, tox, color="#c45c26")
    axes[2].set_title("Toxic fill rate")
    axes[3].bar(names, eqs, color="#00897b")
    axes[3].set_title("Fee-adj equity (secondary)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_md(
    path: Path,
    *,
    verdict: dict[str, Any],
    sizing: dict[str, Any],
    sources: dict[str, str],
    window_rows: list[dict[str, Any]],
    promote: dict[str, Any],
) -> None:
    arms = verdict.get("arms") or {}
    label = verdict.get("label") or verdict.get("verdict")
    lines = [
        "# Inventory hygiene surf",
        "",
        f"**Verdict: {verdict.get('verdict')}** — winner=`{verdict.get('winner')}`"
        + (f" — label=`{label}`" if label else ""),
        "",
        verdict.get("reason") or "",
        "",
        "## Philosophy → policy",
        "",
        "| Philosophy | Policy / flag |",
        "|------------|---------------|",
        "| Many small orders that follow mid | `DENSE_OFFSETS` + `MID_FOLLOW_REQUOTE_BPS` (default OFF) |",
        "| Prefer flat; trade optional | `STRICT_FLAT_EARLY_SOFT` / early_soft close-only (default OFF) |",
        "| Toxic inventory → withdraw | `TOXIC_INV_WITHDRAW` + gate (default OFF) |",
        "| Outer-first as soft pressure rises | `INV_OUTER_FIRST` (default OFF) |",
        "| LIVE unchanged unless hygiene PASS | all flags default OFF; no drop-in |",
        "",
        "## Sizing freeze",
        "",
        f"- Equity reference: `${sizing['equity_usd']:.2f}`",
        f"- Lean clip: `{sizing['lean_clip']}` hard=`{sizing['hard']}` "
        f"soft=`{sizing['soft']:.6g}` pos=`{sizing['max_pos']}`",
        f"- early_soft_frac=`{EARLY_SOFT}` mid_follow_bps=`{MID_FOLLOW_BPS}`",
        "",
        "## Data",
        "",
    ]
    for sym, src in sources.items():
        lines.append(f"- `{sym}`: {src}")
    lines.extend(
        [
            "",
            "## Arm table (mean across windows) — hygiene primary",
            "",
            "| Arm | Time flat | Time-in-ok | max|net| | Toxic fill% | MO 5s | Churn | Fee-adj eq | Hard |",
            "|-----|----------:|-----------:|---------:|------------:|------:|------:|-----------:|-----:|",
        ]
    )
    for name, s in arms.items():
        lines.append(
            "| {arm} | {tf:.2%} | {tib:.2%} | {mx:.6g} | {tox:.1%} | {m5} | {ch:.0f} | {eq:.4f} | {hd} |".format(
                arm=name,
                tf=float(s.get("time_flat_mean") or 0.0),
                tib=float(s.get("time_in_band_ok_mean") or 0.0),
                mx=float(s.get("max_abs_net_mean") or 0.0),
                tox=float(s.get("toxic_fill_rate_mean") or 0.0),
                m5=("—" if s.get("markout_5s_mean") is None else f"{s['markout_5s_mean']:.2f}"),
                ch=float(s.get("mid_follow_churn_mean") or 0.0),
                eq=float(s.get("fee_adj_equity_mean") or 0.0),
                hd=int(s.get("hard_events_sum") or 0),
            )
        )
    lines.extend(["", "## Kill / caution flags", ""])
    kills = verdict.get("kills") or []
    if kills:
        for k in kills:
            lines.append(f"- `{k}`")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Promote recommendation",
            "",
            f"- Verdict: **{verdict.get('verdict')}**",
            f"- {promote.get('summary', '')}",
            "",
            "### Documented knobs (default OFF — do not apply to LIVE)",
            "",
            "```",
        ]
    )
    for k, v in (promote.get("env") or {}).items():
        lines.append(f"{k}={v}")
    lines.extend(
        [
            "```",
            "",
            f"- LIVE drop-in changed: **{promote.get('live_drop_in_changed', False)}**",
            f"- Paper soak: **{promote.get('paper_soak', 'OFF')}**",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT.relative_to(REPO)}`",
            f"- `{PNG_OUT.relative_to(REPO)}`",
            "",
            "Supersedes fee-adj ranking in `LEAN_CLIP_SURF.md` for promote decisions.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    args = ap.parse_args()

    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    n_windows = 1 if args.smoke else max(1, int(args.windows))

    sizing_lean = scale_knobs(EQUITY_USD, clip_follows=False)
    lean_clip = float(sizing_lean.clip_coin)
    hard = float(sizing_lean.max_net_delta_coin)
    max_pos = float(sizing_lean.max_position_coin)
    soft = hard * SOFT_FRAC

    print(
        f"sizing equity={EQUITY_USD} lean_clip={lean_clip} "
        f"hard={hard} soft={soft} pos={max_pos}"
    )

    sources: dict[str, str] = {}
    bars_by: dict[str, list[Bar]] = {}
    for sym in symbols:
        try:
            bars, src = fetch_ohlc(sym)
            if args.smoke:
                bars = bars[-max(180, len(bars) // 10) :]
            bars_by[sym] = bars
            sources[sym] = f"{src} n={len(bars)}"
            print(f"loaded {sym}: {sources[sym]}")
        except Exception as exc:
            sources[sym] = f"FAILED:{exc}"
            print(f"skip {sym}: {exc}")

    if symbols[0] not in bars_by:
        print("FATAL: no PF tape", file=sys.stderr)
        return 2

    arms = arm_specs(lean_clip=lean_clip)
    pf_windows = split_windows(bars_by[symbols[0]], n_windows)
    window_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for wi, pf_slice in enumerate(pf_windows):
        t_lo, t_hi = pf_slice[0].ts, pf_slice[-1].ts
        slice_by = {symbols[0]: pf_slice}
        for sym in symbols[1:]:
            if sym not in bars_by:
                continue
            slice_by[sym] = [b for b in bars_by[sym] if t_lo <= b.ts <= t_hi]
        print(f"window {wi+1}/{len(pf_windows)} bars={len(pf_slice)}")
        for arm in arms:
            row = run_window(
                arm, slice_by, symbols, hard=hard, soft=soft, max_pos=max_pos
            )
            row["window"] = wi
            row["ts_start"] = t_lo
            row["ts_end"] = t_hi
            window_rows.append(row)
            print(
                f"  {arm.name}: flat={row.get('time_flat')} "
                f"tox={row.get('toxic_fill_rate')} "
                f"maxnet={row.get('max_abs_net')} eq={row.get('fee_adj_equity')}"
            )

    verd = verdict_for(window_rows)
    agg_list = list((verd.get("arms") or {}).values())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(agg_list, PNG_OUT)

    v = verd.get("verdict")
    winner = verd.get("winner")
    env_recipe = {
        "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
        "KRAKEN_MM_CLIP_COIN": str(lean_clip),
        "KRAKEN_MM_MAX_LAYERS": "5",
        "KRAKEN_MM_DENSE_OFFSETS": "1",
        "KRAKEN_MM_LAYER_OFFSET_BPS": "0,8,20,40,80",
        "KRAKEN_MM_INV_OUTER_FIRST": "1",
        "KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS": str(MID_FOLLOW_BPS),
        "KRAKEN_MM_TOXIC_INV_WITHDRAW": "1" if winner == "D_dense_toxic" else "0",
        "KRAKEN_MM_STRICT_FLAT_EARLY_SOFT": "1" if winner == "E_strict_flat" else "0",
        "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
        "KRAKEN_MM_MAX_SAME_SIDE_NON_RO": "5",
        "KRAKEN_MM_MIN_LAYER_SEP_BPS": str(MIN_SEP_BPS),
        "KRAKEN_MM_WICK_STINK": "0",
    }
    if v == "PASS":
        promote = {
            "summary": (
                "PASS: hygiene+fee non-negative. Still no LIVE drop-in without "
                "operator review; paper soak optional with recipe."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OPTIONAL",
        }
    elif v == "HYGIENE-ONLY":
        promote = {
            "summary": (
                "HYGIENE-ONLY: inventory metrics improve but fee-adj still "
                "negative — do NOT call this edge. Leave LIVE alone; keep "
                "paper soak OFF. Knobs documented default OFF."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }
    else:
        promote = {
            "summary": (
                "FAIL: keep LIVE at current join+wick; all hygiene flags stay "
                "default OFF; paper lean-surf stays OFF."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - t0,
        "philosophy": "inventory_hygiene_not_edge",
        "sizing": {
            "equity_usd": EQUITY_USD,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "sources": sources,
        "windows": n_windows,
        "window_rows": window_rows,
        "verdict": verd,
        "promote": promote,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_md(
        MD_OUT,
        verdict=verd,
        sizing=payload["sizing"],
        sources=sources,
        window_rows=window_rows,
        promote=promote,
    )
    print(f"verdict={v} winner={winner} label={verd.get('label')}")
    print(f"wrote {JSON_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
