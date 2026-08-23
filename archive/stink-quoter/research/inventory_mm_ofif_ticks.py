#!/usr/bin/env python3
"""Inventory MM research: tick-bar OFIF + volume profile (POC/HVN/LVN/VA).

Pipeline (per ``tick_n``):
  Binance UM aggTrades → N-tick bars → 1m/15m/60m trade bars
    → OFIF magnets (tv_research 3-bar FVG port)
    → tick-bar salad VP (POC, VAH/VAL, macro POC, LVN nodes)
  Causal asof map onto Kraken PF_ 1m decision bars.

Signal variants (research-only target generators):
  - ``baseline_flow`` — production flow_ema only
  - ``ofif_touch`` — MTF OFIF touch/active align on quote side
  - ``lvn_proximity`` — arm when price within ``near_bps`` of mapped LVN
  - ``poc_distance`` — arm when outside session VA toward POC (mean-revert bias)
  - ``combo`` — OFIF touch + LVN proximity + POC distance (all must agree)

Offline only — does not modify live MM runner.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numba import njit

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import fetch_funding, load_pf_dense_bars
from stink_quoter.futures.inventory_mm.signals import (
    DEFAULT_INVENTORY_PARAMS,
    InventoryFeatures,
    MtfSlice,
    OfifColumns,
    build_features_from_ohlcv,
    generate_inventory_targets,
    pf_to_binance_um,
)
from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim
from stink_quoter.strategy.market_profile import MarketProfileSeries
from stink_quoter.strategy.tickbar_profile import (
    DEFAULT_TICK_N,
    compute_tickbar_market_profile,
    map_profile_asof,
)

import futures_research_loop as harness
import futures_tickbar_profile as tickstudy
from tv_ofif_mtf import (
    IMB_THRESH,
    MTF_PERIODS_M,
    OFIF_MAX_ZONES,
    AlignedMtfOfif,
    align_mtf_to_pf,
    build_tape_magnet_series,
)

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")

# Sensible sweep grid (100 = fast scalp; 9000 = slow structural).
TICK_SWEEP_DEFAULT: tuple[int, ...] = (100, 300, 1000, 3000, 9000)
TICK_SWEEP_QUICK: tuple[int, ...] = (300, 1000, 9000)

NEAR_BPS_DEFAULT = 25.0
POC_NEAR_BPS_DEFAULT = 20.0
LVN_NEAR_BPS_DEFAULT = 25.0

FEATURE_DEFINITIONS: dict[str, str] = {
    "tick_bars": "N aggTrades → OHLCV + buy/sell delta (numba pack, incomplete tail dropped)",
    "mtf_trade_bars": "Bucket completed tick bars into 1m / 15m / 60m trade OHLC+flow",
    "ofif_zones": (
        "3-bar OHLC FVG port (tv_research _ofif.pyx) on MTF trade bars; "
        "nearest active top/bottom + touch flags"
    ),
    "session_poc_vah_val": "Prior completed UTC session VA from tick-bar typical×volume histogram",
    "macro_poc_vah_val": "Rolling 24h tick-bar VA refreshed hourly (causal)",
    "lvn_below_above": "Rolling 4h thin-node search refreshed every 30m on tick-bar clock",
    "hvn_below_above": "Rolling 24h histogram local maxima refreshed hourly (nearest HVN below/above close)",
    "vp_asof": "All tick features mapped to PF 1m via end_ts <= decision_ts (no lookahead)",
    "ofif_touch": "MTF OFIF zone fill on 1m/15m/60m trade bars → require touch on quote side",
    "lvn_proximity": "Long when dist(close, lvn_below) <= near_bps; short when dist(close, lvn_above) <= near_bps",
    "poc_distance": (
        "Long when below session POC and outside VA (va_pos=-1) within poc_near_bps of VAL/POC band; "
        "mirror for shorts above VAH"
    ),
    "hvn_support": "Flow + within near_bps of rolling HVN below POC (long) or above POC (short)",
    "combo": "Flow thresh + OFIF touch + LVN proximity + POC distance (AND on quote side)",
}


@dataclass(frozen=True, slots=True)
class AlignedTickFeatures:
    """Tick-bar OFIF + VP aligned to PF 1m bars."""

    tick_n: int
    pair: str
    bn_symbol: str
    n_bars: int
    n_tick_bars: int
    mp: MarketProfileSeries
    mtf: AlignedMtfOfif
    inventory: InventoryFeatures
    hvn_below: np.ndarray
    hvn_above: np.ndarray


@njit(cache=True)
def _adaptive_bin(prices: np.ndarray, floor: float) -> float:
    n = prices.shape[0]
    if n < 8:
        return max(floor, 50.0)
    tmp = prices.copy()
    tmp.sort()
    i5 = int(0.05 * (n - 1))
    i95 = int(0.95 * (n - 1))
    rng = tmp[i95] - tmp[i5]
    return max(floor, rng / 40.0)


@njit(cache=True)
def _nearest_hvn(
    typ: np.ndarray,
    vol: np.ndarray,
    bin_size: float,
    close_ref: float,
) -> tuple:
    n = typ.shape[0]
    if n < 3 or bin_size <= 0.0:
        return np.nan, np.nan
    p0 = typ[0]
    p1 = typ[0]
    for i in range(1, n):
        p = typ[i]
        if p < p0:
            p0 = p
        if p > p1:
            p1 = p
    lo = np.floor(p0 / bin_size) * bin_size - bin_size
    hi = np.ceil(p1 / bin_size) * bin_size + bin_size
    nb = int(np.floor((hi - lo) / bin_size + 0.5)) + 1
    if nb < 3:
        nb = 3
    hist = np.zeros(nb, dtype=np.float64)
    centers = np.empty(nb, dtype=np.float64)
    for j in range(nb):
        centers[j] = lo + (j + 0.5) * bin_size
    for i in range(n):
        idx = int(np.floor((typ[i] - lo) / bin_size))
        if idx < 0:
            idx = 0
        elif idx >= nb:
            idx = nb - 1
        hist[idx] += vol[i]
    hvn_b = np.nan
    hvn_a = np.nan
    for j in range(1, nb - 1):
        v = hist[j]
        if v <= 0.0:
            continue
        if v > hist[j - 1] and v >= hist[j + 1]:
            cj = centers[j]
            if cj < close_ref:
                if np.isnan(hvn_b) or cj > hvn_b:
                    hvn_b = cj
            elif cj > close_ref:
                if np.isnan(hvn_a) or cj < hvn_a:
                    hvn_a = cj
    return hvn_b, hvn_a


@njit(cache=True)
def _rolling_hvn(
    end_ts: np.ndarray,
    typ: np.ndarray,
    vol: np.ndarray,
    close: np.ndarray,
    lookback_s: float,
    refresh_s: float,
) -> tuple:
    n = end_ts.shape[0]
    hvn_b = np.full(n, np.nan)
    hvn_a = np.full(n, np.nan)
    cur_b = cur_a = np.nan
    last_t = -1e300
    i0 = 0
    for i in range(n):
        t = end_ts[i]
        while i0 < i and end_ts[i0] <= t - lookback_s:
            i0 += 1
        if i > 0 and (t - last_t) >= refresh_s:
            a = i0
            b = i
            if b - a >= 8:
                bs = _adaptive_bin(typ[a:b], 1.0)
                cur_b, cur_a = _nearest_hvn(typ[a:b], vol[a:b], bs, close[i - 1])
                last_t = t
        hvn_b[i] = cur_b
        hvn_a[i] = cur_a
    return hvn_b, hvn_a


def _asof_f64(src_ts: np.ndarray, src: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    out = np.full(dst_ts.shape[0], np.nan, dtype=np.float64)
    if src_ts.size == 0 or dst_ts.size == 0:
        return out
    idx = np.searchsorted(src_ts, dst_ts, side="right") - 1
    ok = idx >= 0
    out[ok] = src[idx[ok]]
    return out


def _mp_vp_flags(
    close: np.ndarray,
    poc: np.ndarray,
    vah: np.ndarray,
    val: np.ndarray,
    *,
    near_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = close.shape[0]
    in_va = np.ones(n, dtype=np.bool_)
    near_poc = np.zeros(n, dtype=np.bool_)
    below_poc = np.zeros(n, dtype=np.bool_)
    val_touch = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if np.isfinite(vah[i]) and np.isfinite(val[i]):
            in_va[i] = val[i] <= close[i] <= vah[i]
        if np.isfinite(poc[i]):
            below_poc[i] = close[i] <= poc[i]
            near_poc[i] = _dist_bps(float(close[i]), float(poc[i])) <= near_bps
        if np.isfinite(val[i]):
            val_touch[i] = _dist_bps(float(close[i]), float(val[i])) <= near_bps
    return in_va, near_poc, below_poc, val_touch


def _dist_bps(px: float, level: float) -> float:
    if not (np.isfinite(px) and np.isfinite(level) and px > 0):
        return 1e9
    return abs(px - level) / px * 1e4


def _near_level(close: np.ndarray, level: np.ndarray, near_bps: float) -> np.ndarray:
    out = np.zeros(close.shape[0], dtype=np.bool_)
    for i in range(close.shape[0]):
        lv = float(level[i])
        if np.isfinite(lv):
            out[i] = _dist_bps(float(close[i]), lv) <= float(near_bps)
    return out


def build_aligned_tick_features(
    pair: str,
    bars,
    *,
    tick_n: int = DEFAULT_TICK_N,
) -> AlignedTickFeatures:
    """Build tick-bar OFIF MTF + VP mapped onto ``bars`` (DenseBars)."""
    bn = pf_to_binance_um(pair)
    tb = tickstudy.load_or_build_tickbars(bn, int(tick_n))
    decision = np.asarray(bars.ts, dtype=np.float64)
    mid = np.asarray(bars.close, dtype=np.float64)

    mp_tick = compute_tickbar_market_profile(tb)
    mp_pf = map_profile_asof(mp_tick, tb.end_ts, decision)

    hvn_b, hvn_a = _rolling_hvn(
        np.asarray(tb.end_ts, dtype=np.float64),
        np.asarray(tb.typical, dtype=np.float64),
        np.asarray(tb.volume, dtype=np.float64),
        np.asarray(tb.close, dtype=np.float64),
        86400.0,
        3600.0,
    )
    hvn_below = _asof_f64(tb.end_ts, hvn_b, decision)
    hvn_above = _asof_f64(tb.end_ts, hvn_a, decision)

    series = {
        p: build_tape_magnet_series(tb, p, max_zones=OFIF_MAX_ZONES, imb_thresh=IMB_THRESH)
        for p in MTF_PERIODS_M
    }
    mtf = align_mtf_to_pf(series, decision, mid, book_feats=None)

    mtf_ofif: dict[int, OfifColumns] = {}
    mtf_flow: dict[int, np.ndarray] = {}
    n = len(bars)
    close = np.asarray(bars.close, dtype=np.float64)
    poc = np.asarray(mp_pf.poc, dtype=np.float64)
    vah = np.asarray(mp_pf.vah, dtype=np.float64)
    val = np.asarray(mp_pf.val, dtype=np.float64)
    in_va, near_poc, below_poc, val_touch = _mp_vp_flags(
        close, poc, vah, val, near_bps=POC_NEAR_BPS_DEFAULT
    )

    for j, period in enumerate(mtf.periods):
        mtf_ofif[period] = OfifColumns(
            top_active=mtf.top_active[:, j].astype(np.int32),
            bottom_active=mtf.bot_active[:, j].astype(np.int32),
            nearest_top_top=np.full(n, np.nan),
            nearest_top_bottom=np.full(n, np.nan),
            nearest_bottom_top=np.full(n, np.nan),
            nearest_bottom_bottom=np.full(n, np.nan),
            touch_top=mtf.touch_top[:, j],
            touch_bottom=mtf.touch_bot[:, j],
        )
        mtf_flow[period] = (mtf.dist_bot_bps[:, j] - mtf.dist_top_bps[:, j]) * 1e-4

    feats = build_features_from_ohlcv(
        open_=bars.open,
        high=bars.high,
        low=bars.low,
        close=bars.close,
        volume=bars.volume,
        buy_vol=bars.buy_vol,
        sell_vol=bars.sell_vol,
        mtf_ofif=mtf_ofif,
        mtf_flow=mtf_flow,
    )

    # Replace stub MTF VP flags with tick-bar session VA (same on all periods — POC overlaps).
    mtf_slices = dict(feats.mtf)
    for period in mtf_slices:
        mtf_slices[period] = MtfSlice(
            period_m=period,
            ofif_bottom_active=mtf_slices[period].ofif_bottom_active,
            ofif_top_active=mtf_slices[period].ofif_top_active,
            ofif_touch_bottom=mtf_slices[period].ofif_touch_bottom,
            ofif_touch_top=mtf_slices[period].ofif_touch_top,
            flow_ema=mtf_slices[period].flow_ema,
            below_poc=below_poc,
            in_value_area=in_va,
        )

    inv = replace(
        feats,
        vp_near_poc=near_poc,
        vp_in_value_area=in_va,
        vp_below_poc=below_poc,
        vp_val_touch=val_touch,
        mtf=mtf_slices,
    )

    return AlignedTickFeatures(
        tick_n=int(tick_n),
        pair=pair,
        bn_symbol=bn,
        n_bars=n,
        n_tick_bars=len(tb),
        mp=mp_pf,
        mtf=mtf,
        inventory=inv,
        hvn_below=hvn_below,
        hvn_above=hvn_above,
    )


def _mtf_ofif_bid(mtf: AlignedMtfOfif, i: int, *, mode: str = "touch") -> bool:
    if mode == "touch":
        return bool(np.any(mtf.touch_bot[i]))
    return bool(np.any(mtf.bot_active[i]))


def _mtf_ofif_ask(mtf: AlignedMtfOfif, i: int, *, mode: str = "touch") -> bool:
    if mode == "touch":
        return bool(np.any(mtf.touch_top[i]))
    return bool(np.any(mtf.top_active[i]))


def _hvn_bid(
    hvn_below: np.ndarray,
    close: np.ndarray,
    i: int,
    near_bps: float,
    *,
    below_poc: np.ndarray,
) -> bool:
    lv = float(hvn_below[i])
    if not (np.isfinite(lv) and bool(below_poc[i])):
        return False
    return _dist_bps(float(close[i]), lv) <= near_bps


def _hvn_ask(
    hvn_above: np.ndarray,
    close: np.ndarray,
    i: int,
    near_bps: float,
    *,
    below_poc: np.ndarray,
) -> bool:
    lv = float(hvn_above[i])
    if not (np.isfinite(lv) and not bool(below_poc[i])):
        return False
    return _dist_bps(float(close[i]), lv) <= near_bps


def _lvn_bid(mp: MarketProfileSeries, close: np.ndarray, i: int, near_bps: float) -> bool:
    lv = float(mp.lvn_below[i])
    if not np.isfinite(lv):
        return False
    return _dist_bps(float(close[i]), lv) <= near_bps


def _lvn_ask(mp: MarketProfileSeries, close: np.ndarray, i: int, near_bps: float) -> bool:
    lv = float(mp.lvn_above[i])
    if not np.isfinite(lv):
        return False
    return _dist_bps(float(close[i]), lv) <= near_bps


def _poc_bid(mp: MarketProfileSeries, close: np.ndarray, i: int, near_bps: float) -> bool:
    poc = float(mp.poc[i])
    val = float(mp.val[i])
    if not (np.isfinite(poc) and np.isfinite(val)):
        return False
    if int(mp.va_pos[i]) != -1:
        return False
    ref = min(poc, val)
    return _dist_bps(float(close[i]), ref) <= near_bps


def _poc_ask(mp: MarketProfileSeries, close: np.ndarray, i: int, near_bps: float) -> bool:
    poc = float(mp.poc[i])
    vah = float(mp.vah[i])
    if not (np.isfinite(poc) and np.isfinite(vah)):
        return False
    if int(mp.va_pos[i]) != 1:
        return False
    ref = max(poc, vah)
    return _dist_bps(float(close[i]), ref) <= near_bps


def generate_ofif_vp_targets(
    aligned: AlignedTickFeatures,
    variant: str,
    *,
    inventory_params: dict[str, Any] | None = None,
    near_bps: float = NEAR_BPS_DEFAULT,
    lvn_near_bps: float = LVN_NEAR_BPS_DEFAULT,
    poc_near_bps: float = POC_NEAR_BPS_DEFAULT,
    ofif_mode: str = "touch",
) -> np.ndarray:
    """Research target generator for OFIF/VP variants."""
    v = variant.lower().strip()
    if v == "baseline_flow":
        return generate_inventory_targets(aligned.inventory, inventory_params=inventory_params)

    if v == "ofif_touch":
        ip = {
            **DEFAULT_INVENTORY_PARAMS,
            **(inventory_params or {}),
            "use_flow_quotes": True,
            "use_mtf_ofif_quotes": True,
            "require_mtf_ofif_align": True,
            "mtf_ofif_mode": ofif_mode,
        }
        return generate_inventory_targets(aligned.inventory, inventory_params=ip)

    feats = aligned.inventory
    mp = aligned.mp
    mtf = aligned.mtf
    close = np.asarray(feats.close, dtype=np.float64)
    below_poc = feats.vp_below_poc
    hvn_b = aligned.hvn_below
    hvn_a = aligned.hvn_above
    ip = {**DEFAULT_INVENTORY_PARAMS, **(inventory_params or {})}
    max_inv = float(ip["max_inventory"])
    quote_size = float(ip["quote_size"])
    gamma = float(ip["inventory_skew_gamma"])
    flow_thresh = float(ip["flow_quote_thresh"])
    vol_scale = float(ip["vol_quote_scale"])
    use_vol_widen = bool(ip["use_vol_widen"])
    tox_skip = float(ip.get("toxicity_skip", 0.75))
    basis_skip = float(ip.get("basis_skip_bps", 0.0))
    tox = feats.toxicity if feats.toxicity is not None else np.zeros(feats.n)
    basis = feats.basis_bps if feats.basis_bps is not None else np.zeros(feats.n)

    n = feats.n
    targets = np.zeros(n, dtype=np.float64)
    inventory = 0.0

    for i in range(n):
        if tox.size > i and np.isfinite(tox[i]) and tox[i] >= tox_skip:
            targets[i] = inventory
            continue
        if basis_skip > 0.0 and basis.size > i and np.isfinite(basis[i]) and abs(basis[i]) >= basis_skip:
            targets[i] = inventory
            continue

        vol_r = float(feats.vol_ratio[i]) if np.isfinite(feats.vol_ratio[i]) else 0.0
        flow = float(feats.flow_ema[i]) if np.isfinite(feats.flow_ema[i]) else 0.0
        vol_mult = 1.0 + vol_scale * vol_r if use_vol_widen else 1.0
        eff_gamma = gamma * vol_mult
        skew = -eff_gamma * inventory * vol_r * vol_r

        flow_bid = flow >= flow_thresh
        flow_ask = flow <= -flow_thresh

        bid = ask = False
        if v == "lvn_proximity":
            bid = flow_bid and _lvn_bid(mp, close, i, lvn_near_bps)
            ask = flow_ask and _lvn_ask(mp, close, i, lvn_near_bps)
        elif v == "poc_distance":
            bid = flow_bid and _poc_bid(mp, close, i, poc_near_bps)
            ask = flow_ask and _poc_ask(mp, close, i, poc_near_bps)
        elif v == "hvn_support":
            bid = flow_bid and _hvn_bid(hvn_b, close, i, near_bps, below_poc=below_poc)
            ask = flow_ask and _hvn_ask(hvn_a, close, i, near_bps, below_poc=below_poc)
        elif v == "combo":
            bid = (
                flow_bid
                and _mtf_ofif_bid(mtf, i, mode=ofif_mode)
                and _lvn_bid(mp, close, i, lvn_near_bps)
                and _poc_bid(mp, close, i, poc_near_bps)
            )
            ask = (
                flow_ask
                and _mtf_ofif_ask(mtf, i, mode=ofif_mode)
                and _lvn_ask(mp, close, i, lvn_near_bps)
                and _poc_ask(mp, close, i, poc_near_bps)
            )
        else:
            raise ValueError(f"unknown variant: {variant}")

        target = inventory + skew
        if bid and inventory < max_inv:
            target = min(max_inv, target + quote_size)
        if ask and inventory > -max_inv:
            target = max(-max_inv, target - quote_size)
        target = float(np.clip(target, -max_inv, max_inv))
        targets[i] = target
        inventory = target

    return targets


VARIANT_LABELS: tuple[str, ...] = (
    "baseline_flow",
    "ofif_touch",
    "lvn_proximity",
    "poc_distance",
    "hvn_support",
    "combo",
)


def run_pair_sim(
    pair: str,
    start: str,
    end: str,
    *,
    tick_n: int,
    variant: str,
    fill_profile: str,
    pair_cap_usd: float = 10.0,
    aligned_cache: dict[tuple[str, int], AlignedTickFeatures] | None = None,
) -> dict[str, Any]:
    dense, _ = load_pf_dense_bars(pair, start=start, end=end)
    if len(dense) < 50:
        return {"status": "insufficient_bars", "bars": len(dense)}

    cache = aligned_cache if aligned_cache is not None else {}
    key = (pair, int(tick_n))
    if key not in cache:
        cache[key] = build_aligned_tick_features(pair, dense, tick_n=int(tick_n))
    aligned = cache[key]

    targets = generate_ofif_vp_targets(aligned, variant)
    fund = fetch_funding(pair)
    sim = run_inventory_rebalance_sim(
        dense,
        targets,
        config=InventorySimConfig(pair_cap_usd=pair_cap_usd),
        funding_ts=fund.ts,
        funding_rates=fund.relative_rate,
        profile=fill_profile,
    )
    s = sim.summary()
    return {
        "status": "ok",
        "pair": pair,
        "tick_n": int(tick_n),
        "variant": variant,
        "fill_profile": fill_profile,
        "n_tick_bars": aligned.n_tick_bars,
        "binance_um": aligned.bn_symbol,
        **s,
    }


def _portfolio(rows: list[dict[str, Any]], *, fill_profile: str) -> dict[str, Any]:
    sub = [r for r in rows if r.get("fill_profile") == fill_profile and r.get("status") == "ok"]
    if not sub:
        return {"net_pnl_usd": 0.0, "max_dd_usd": 0.0, "fills": 0}
    return {
        "net_pnl_usd": float(sum(float(r.get("net_pnl_usd") or 0) for r in sub)),
        "max_dd_usd": float(sum(float(r.get("max_dd_usd") or 0) for r in sub)),
        "fills": int(sum(int(r.get("fills") or 0) for r in sub)),
    }


def feature_diagnostics(aligned: AlignedTickFeatures) -> dict[str, Any]:
    mp = aligned.mp
    close = aligned.inventory.close
    return {
        "tick_n": aligned.tick_n,
        "pair": aligned.pair,
        "n_tick_bars": aligned.n_tick_bars,
        "n_pf_bars": aligned.n_bars,
        "frac_va_defined": float(np.isfinite(mp.val).mean()),
        "frac_poc_defined": float(np.isfinite(mp.poc).mean()),
        "frac_lvn_below": float(np.isfinite(mp.lvn_below).mean()),
        "frac_lvn_above": float(np.isfinite(mp.lvn_above).mean()),
        "frac_hvn_below": float(np.isfinite(aligned.hvn_below).mean()),
        "frac_hvn_above": float(np.isfinite(aligned.hvn_above).mean()),
        "frac_outside_va": float(np.mean(mp.va_pos != 0)),
        "mean_ofif_touch_bot_1m": float(np.mean(aligned.mtf.touch_bot[:, 0])) if aligned.mtf.touch_bot.size else 0.0,
        "mean_ofif_touch_top_1m": float(np.mean(aligned.mtf.touch_top[:, 0])) if aligned.mtf.touch_top.size else 0.0,
        "mean_dist_poc_bps": float(
            np.nanmean(
                np.abs(close - np.where(np.isfinite(mp.poc), mp.poc, np.nan))
                / np.maximum(close, 1e-12)
                * 1e4
            )
        ),
    }
