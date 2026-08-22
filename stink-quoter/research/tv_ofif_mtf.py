#!/usr/bin/env python3
"""MTF OFIF overlay from Binance trades + book depth (not candle flow EMA).

Honest lineage
--------------
- ``tv_research`` OFIF (``indicators/_ofif.pyx::compute_ofif_arrays``) is a
  **3-bar OHLC FVG** zone tracker on Binance USDM *klines* — not L2, not
  aggTrades. Tick/book is Phase 4 planned only.
- Prior ``research/tv_research_bench.py`` scored **resampled 1m buy/sell EMA**
  (spot-flow proxy). That is **not OFIF**.

This bench builds OFIF-shaped magnets on **trade-aggregated** time bars from
Binance Vision UM ``aggTrades`` (via cached 300-tick bars), overlays Vision
``bookDepth`` band imbalance for fill probability, and sizes arms
skip/half/full. Liquidation archives are probed and documented; they do not
cover the 2026 train/holdout window (see ``TV_OFIF_MTF.md``).

Offline only — no live deploy / restart.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.data.binance_vision import PF_TO_BINANCE_UM, pf_binance_symbol
from stink_quoter.futures.binance_depth import (
    asof_feature_row,
    compute_depth_features,
    load_book_depth,
    pf_binance_depth_symbol,
)
from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import _to_unix, slice_fut_pair
from stink_quoter.futures.fee_hurdle import LiveFeeHurdleGate
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import prepare_fut_pair, run_futures_backtest
from stink_quoter.strategy.tickbar_profile import TickBars

import futures_research_loop as harness
import futures_tickbar_profile as tickstudy

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "tv_ofif_mtf.json"
OUT_MD = RESEARCH / "TV_OFIF_MTF.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")
MTF_PERIODS_M = (1, 15, 60)
TICK_N = 300
OFIF_MAX_ZONES = 50
IMB_THRESH = 0.55  # |delta|/vol for tape imbalance magnet spawn

ENTRY_PACK = {
    "sell_flow_arm": False,
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
}

# CM Vision liq mapping (proxy only; not used when archives missing).
PF_TO_CM_PERP: dict[str, str] = {
    "PF_XBTUSD": "BTCUSD_PERP",
    "PF_ETHUSD": "ETHUSD_PERP",
    "PF_SOLUSD": "SOLUSD_PERP",
    "PF_XRPUSD": "XRPUSD_PERP",
    "PF_ADAUSD": "ADAUSD_PERP",
    "PF_LINKUSD": "LINKUSD_PERP",
    "PF_BNBUSD": "BNBUSD_PERP",
}


# ---------------------------------------------------------------------------
# Pure-Python port of tv_research.indicators._ofif.compute_ofif_arrays
# ---------------------------------------------------------------------------

ZONE_TOP = 1
ZONE_BOTTOM = 2


@dataclass(frozen=True, slots=True)
class OfifColumns:
    top_active: np.ndarray
    bottom_active: np.ndarray
    nearest_top_top: np.ndarray
    nearest_top_bottom: np.ndarray
    nearest_bottom_top: np.ndarray
    nearest_bottom_bottom: np.ndarray
    touch_top: np.ndarray
    touch_bottom: np.ndarray


def compute_ofif_arrays(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    max_zones: int = 50,
) -> OfifColumns:
    """Port of ``tv_research.indicators._ofif.compute_ofif_arrays`` (OHLC FVG).

    Cited source: ``/home/dev/dev/tv_research/python/src/tv_research/indicators/_ofif.pyx``.
    Zones form on 3-bar inefficiencies; fill when later bars intersect the gap.
    """
    o = np.ascontiguousarray(open_, dtype=np.float64)
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    n = int(o.shape[0])
    cap = max(int(max_zones), 1)

    top_active = np.zeros(n, dtype=np.int32)
    bottom_active = np.zeros(n, dtype=np.int32)
    nearest_top_top = np.full(n, np.nan, dtype=np.float64)
    nearest_top_bottom = np.full(n, np.nan, dtype=np.float64)
    nearest_bottom_top = np.full(n, np.nan, dtype=np.float64)
    nearest_bottom_bottom = np.full(n, np.nan, dtype=np.float64)
    touch_top = np.zeros(n, dtype=np.bool_)
    touch_bottom = np.zeros(n, dtype=np.bool_)

    z_kind = np.zeros(cap, dtype=np.int8)
    z_top = np.zeros(cap, dtype=np.float64)
    z_bottom = np.zeros(cap, dtype=np.float64)
    z_created = np.zeros(cap, dtype=np.int32)
    z_filled = np.zeros(cap, dtype=np.uint8)
    z_count = 0
    z_head = 0

    for i in range(n):
        if i >= 2:
            # Top zone (resistance gap): low[i-2] > high[i]
            if l[i - 2] <= o[i - 1] and h[i] >= c[i - 1] and l[i - 2] > h[i]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                z_kind[slot] = ZONE_TOP
                z_top[slot] = l[i - 2]
                z_bottom[slot] = h[i]
                z_created[slot] = i
                z_filled[slot] = 0
            # Bottom zone (support gap): low[i] > high[i-2]
            if h[i - 2] >= o[i - 1] and l[i] <= c[i - 1] and l[i] > h[i - 2]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                z_kind[slot] = ZONE_BOTTOM
                z_top[slot] = l[i]
                z_bottom[slot] = h[i - 2]
                z_created[slot] = i
                z_filled[slot] = 0

        n_top = 0
        n_bottom = 0
        best_top_bottom = math.inf
        best_top_top = math.nan
        best_top_bot = math.nan
        best_bottom_top = -math.inf
        best_bottom_top_v = math.nan
        best_bottom_bot = math.nan
        has_top_pick = False
        has_bottom_pick = False

        for j in range(z_count):
            slot = (z_head + j) % cap
            if z_filled[slot]:
                continue
            kind = int(z_kind[slot])
            top_v = float(z_top[slot])
            bot_v = float(z_bottom[slot])
            created = int(z_created[slot])
            if i > created and (l[i] <= top_v and h[i] >= bot_v):
                z_filled[slot] = 1
                if kind == ZONE_TOP:
                    touch_top[i] = True
                else:
                    touch_bottom[i] = True
                continue
            if kind == ZONE_TOP:
                n_top += 1
                if bot_v >= h[i] and bot_v < best_top_bottom:
                    best_top_bottom = bot_v
                    best_top_top = top_v
                    best_top_bot = bot_v
                    has_top_pick = True
                elif not has_top_pick:
                    best_top_bottom = bot_v
                    best_top_top = top_v
                    best_top_bot = bot_v
                    has_top_pick = True
            else:
                n_bottom += 1
                if top_v <= l[i] and top_v > best_bottom_top:
                    best_bottom_top = top_v
                    best_bottom_top_v = top_v
                    best_bottom_bot = bot_v
                    has_bottom_pick = True
                elif not has_bottom_pick:
                    best_bottom_top = top_v
                    best_bottom_top_v = top_v
                    best_bottom_bot = bot_v
                    has_bottom_pick = True

        top_active[i] = n_top
        bottom_active[i] = n_bottom
        if has_top_pick:
            nearest_top_top[i] = best_top_top
            nearest_top_bottom[i] = best_top_bot
        if has_bottom_pick:
            nearest_bottom_top[i] = best_bottom_top_v
            nearest_bottom_bottom[i] = best_bottom_bot

    return OfifColumns(
        top_active,
        bottom_active,
        nearest_top_top,
        nearest_top_bottom,
        nearest_bottom_top,
        nearest_bottom_bottom,
        touch_top,
        touch_bottom,
    )


# ---------------------------------------------------------------------------
# Trade-time bars + tape imbalance magnets (MTF on imbalance series)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimeBars:
    """Fixed-minute OHLCV + aggressor flow from completed tick bars."""

    period_m: int
    end_ts: np.ndarray  # unix seconds (bucket end)
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    buy_vol: np.ndarray
    sell_vol: np.ndarray
    delta: np.ndarray
    imb: np.ndarray  # (buy-sell)/(buy+sell)


def tickbars_to_time_bars(tb: TickBars, period_m: int) -> TimeBars:
    """Bucket completed tick bars into ``period_m``-minute trade OHLC+flow."""
    p = max(int(period_m), 1)
    period_s = float(p) * 60.0
    end = np.asarray(tb.end_ts, dtype=np.float64)
    if end.size == 0:
        z = np.empty(0, dtype=np.float64)
        return TimeBars(p, z, z, z, z, z, z, z, z, z, z)
    bucket = np.floor(end / period_s).astype(np.int64)
    # contiguous group by bucket
    change = np.r_[True, bucket[1:] != bucket[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], bucket.size]
    n = int(starts.size)
    o = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)
    buy = np.empty(n, dtype=np.float64)
    sell = np.empty(n, dtype=np.float64)
    ets = np.empty(n, dtype=np.float64)
    for i, (a, b) in enumerate(zip(starts, ends)):
        o[i] = tb.open[a]
        h[i] = float(np.max(tb.high[a:b]))
        l[i] = float(np.min(tb.low[a:b]))
        c[i] = tb.close[b - 1]
        vol[i] = float(np.sum(tb.volume[a:b]))
        buy[i] = float(np.sum(tb.buy_vol[a:b]))
        sell[i] = float(np.sum(tb.sell_vol[a:b]))
        ets[i] = (float(bucket[a]) + 1.0) * period_s  # causal bucket close
    tot = np.maximum(buy + sell, 1e-12)
    delta = buy - sell
    imb = delta / tot
    return TimeBars(p, ets, o, h, l, c, vol, buy, sell, delta, imb)


@dataclass(frozen=True, slots=True)
class TapeMagnetSeries:
    """OFIF-shaped magnets on trade time bars + stacked-imbalance nodes."""

    period_m: int
    end_ts: np.ndarray
    ofif: OfifColumns
    # Extra tape magnets: price node of extreme |imb| bars (unfilled until pierced)
    imb_top_px: np.ndarray  # nearest sell-imbalance magnet above
    imb_bot_px: np.ndarray  # nearest buy-imbalance magnet below
    imb_top_str: np.ndarray
    imb_bot_str: np.ndarray
    intensity: np.ndarray  # vol / bar duration proxy (accel)


def build_tape_magnet_series(
    tb: TickBars,
    period_m: int,
    *,
    max_zones: int = OFIF_MAX_ZONES,
    imb_thresh: float = IMB_THRESH,
) -> TapeMagnetSeries:
    bars = tickbars_to_time_bars(tb, period_m)
    n = int(bars.end_ts.size)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int32)
        zb = np.empty(0, dtype=np.bool_)
        empty = OfifColumns(zi, zi, z, z, z, z, zb, zb)
        return TapeMagnetSeries(period_m, z, empty, z, z, z, z, z)

    ofif = compute_ofif_arrays(
        bars.open, bars.high, bars.low, bars.close, max_zones=max_zones
    )

    # Stacked imbalance magnets (tape location, not candle-only gap).
    imb_top_px = np.full(n, np.nan, dtype=np.float64)
    imb_bot_px = np.full(n, np.nan, dtype=np.float64)
    imb_top_str = np.zeros(n, dtype=np.float64)
    imb_bot_str = np.zeros(n, dtype=np.float64)
    tops: list[tuple[float, float]] = []  # (px, strength) sell magnets
    bots: list[tuple[float, float]] = []
    intensity = np.zeros(n, dtype=np.float64)
    for i in range(n):
        # intensity vs trailing median
        intensity[i] = float(bars.volume[i])
        imb = float(bars.imb[i])
        px = float(bars.close[i])
        if abs(imb) >= float(imb_thresh) and bars.volume[i] > 0:
            if imb < 0:
                tops.append((px, abs(imb)))
                if len(tops) > max_zones:
                    tops = tops[-max_zones:]
            else:
                bots.append((px, abs(imb)))
                if len(bots) > max_zones:
                    bots = bots[-max_zones:]
        # expire when price pierces
        if tops:
            tops = [(p, s) for p, s in tops if not (bars.high[i] >= p)]
        if bots:
            bots = [(p, s) for p, s in bots if not (bars.low[i] <= p)]
        # nearest above / below relative to close
        above = [(p, s) for p, s in tops if p >= px]
        below = [(p, s) for p, s in bots if p <= px]
        if above:
            p, s = min(above, key=lambda t: t[0])
            imb_top_px[i] = p
            imb_top_str[i] = s
        if below:
            p, s = max(below, key=lambda t: t[0])
            imb_bot_px[i] = p
            imb_bot_str[i] = s

    # normalize intensity vs rolling median
    if n >= 5:
        med = np.empty(n, dtype=np.float64)
        for i in range(n):
            j0 = max(0, i - 19)
            med[i] = float(np.median(intensity[j0 : i + 1]))
        intensity = intensity / np.maximum(med, 1e-12)

    return TapeMagnetSeries(
        period_m,
        bars.end_ts,
        ofif,
        imb_top_px,
        imb_bot_px,
        imb_top_str,
        imb_bot_str,
        intensity,
    )


def _asof(src_ts: np.ndarray, src: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    out = np.full(dst_ts.shape[0], np.nan, dtype=np.float64)
    if src_ts.size == 0 or dst_ts.size == 0:
        return out
    idx = np.searchsorted(src_ts, dst_ts, side="right") - 1
    ok = idx >= 0
    out[ok] = src[idx[ok]]
    return out


def _asof_bool(src_ts: np.ndarray, src: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    out = np.zeros(dst_ts.shape[0], dtype=np.bool_)
    if src_ts.size == 0 or dst_ts.size == 0:
        return out
    idx = np.searchsorted(src_ts, dst_ts, side="right") - 1
    ok = idx >= 0
    out[ok] = src[idx[ok]]
    return out


@dataclass(frozen=True, slots=True)
class AlignedMtfOfif:
    """Per-PF-bar MTF OFIF + tape magnet features (causal asof)."""

    periods: tuple[int, ...]
    ts: np.ndarray  # unix seconds, aligned 1:1 with PF bars
    # shape (n_bars, n_periods)
    dist_bot_bps: np.ndarray
    dist_top_bps: np.ndarray
    bot_active: np.ndarray
    top_active: np.ndarray
    touch_bot: np.ndarray
    touch_top: np.ndarray
    imb_dist_bot_bps: np.ndarray
    imb_dist_top_bps: np.ndarray
    imb_bot_str: np.ndarray
    imb_top_str: np.ndarray
    intensity: np.ndarray
    book_wimb: np.ndarray  # asof book weighted imbalance
    book_valid: np.ndarray

    def slice_ts(self, start: str, end: str) -> "AlignedMtfOfif":
        """Match ``slice_fut_pair`` half-open window so ``j`` indexes agree."""
        t0 = float(_to_unix(start))
        t1 = float(_to_unix(end))
        m = (self.ts >= t0) & (self.ts < t1)
        return AlignedMtfOfif(
            self.periods,
            self.ts[m],
            self.dist_bot_bps[m],
            self.dist_top_bps[m],
            self.bot_active[m],
            self.top_active[m],
            self.touch_bot[m],
            self.touch_top[m],
            self.imb_dist_bot_bps[m],
            self.imb_dist_top_bps[m],
            self.imb_bot_str[m],
            self.imb_top_str[m],
            self.intensity[m],
            self.book_wimb[m],
            self.book_valid[m],
        )


def align_mtf_to_pf(
    series_by_period: dict[int, TapeMagnetSeries],
    decision_ts: np.ndarray,
    mid: np.ndarray,
    book_feats,
) -> AlignedMtfOfif:
    n = int(decision_ts.size)
    periods = tuple(sorted(series_by_period.keys()))
    pcount = len(periods)
    dist_bot = np.full((n, pcount), np.nan)
    dist_top = np.full((n, pcount), np.nan)
    bot_act = np.zeros((n, pcount), dtype=np.bool_)
    top_act = np.zeros((n, pcount), dtype=np.bool_)
    touch_b = np.zeros((n, pcount), dtype=np.bool_)
    touch_t = np.zeros((n, pcount), dtype=np.bool_)
    imb_db = np.full((n, pcount), np.nan)
    imb_dt = np.full((n, pcount), np.nan)
    imb_bs = np.zeros((n, pcount))
    imb_ts = np.zeros((n, pcount))
    inten = np.zeros((n, pcount))

    dst = np.asarray(decision_ts, dtype=np.float64)
    px = np.asarray(mid, dtype=np.float64)

    for pi, period in enumerate(periods):
        s = series_by_period[period]
        src = s.end_ts
        nbt = _asof(src, s.ofif.nearest_bottom_top, dst)
        ntt = _asof(src, s.ofif.nearest_top_bottom, dst)
        bot_act[:, pi] = _asof_bool(src, s.ofif.bottom_active > 0, dst)
        top_act[:, pi] = _asof_bool(src, s.ofif.top_active > 0, dst)
        touch_b[:, pi] = _asof_bool(src, s.ofif.touch_bottom, dst)
        touch_t[:, pi] = _asof_bool(src, s.ofif.touch_top, dst)
        with np.errstate(divide="ignore", invalid="ignore"):
            dist_bot[:, pi] = (px - nbt) / np.maximum(px, 1e-12) * 1e4
            dist_top[:, pi] = (ntt - px) / np.maximum(px, 1e-12) * 1e4
        ib = _asof(src, s.imb_bot_px, dst)
        it = _asof(src, s.imb_top_px, dst)
        with np.errstate(divide="ignore", invalid="ignore"):
            imb_db[:, pi] = (px - ib) / np.maximum(px, 1e-12) * 1e4
            imb_dt[:, pi] = (it - px) / np.maximum(px, 1e-12) * 1e4
        imb_bs[:, pi] = np.nan_to_num(_asof(src, s.imb_bot_str, dst), nan=0.0)
        imb_ts[:, pi] = np.nan_to_num(_asof(src, s.imb_top_str, dst), nan=0.0)
        inten[:, pi] = np.nan_to_num(_asof(src, s.intensity, dst), nan=0.0)

    book_wimb = np.zeros(n, dtype=np.float64)
    book_valid = np.zeros(n, dtype=np.bool_)
    if book_feats is not None and len(book_feats) > 0:
        for i in range(n):
            row = asof_feature_row(
                book_feats, int(dst[i] * 1000.0), lag_ms=0, max_staleness_ms=120_000
            )
            if row.get("valid"):
                book_valid[i] = True
                book_wimb[i] = float(row.get("weighted_imbalance") or 0.0)

    return AlignedMtfOfif(
        periods,
        dst.copy(),
        dist_bot,
        dist_top,
        bot_act,
        top_act,
        touch_b,
        touch_t,
        imb_db,
        imb_dt,
        imb_bs,
        imb_ts,
        inten,
        book_wimb,
        book_valid,
    )


# ---------------------------------------------------------------------------
# Fill probability + gate
# ---------------------------------------------------------------------------


def implied_fill_features(
    aligned: AlignedMtfOfif,
    j: int,
    *,
    side: str,
    near_bps: float = 25.0,
) -> dict[str, float | bool | int]:
    """Where the imbalance is → fill_p for a resting stink quote."""
    short = str(side).lower().startswith("s")
    periods = aligned.periods
    # Prefer 1m as LTF, 15+60 as HTF
    idx = {p: i for i, p in enumerate(periods)}
    ltf = idx.get(1, 0)
    htf_ix = [idx[p] for p in periods if p >= 15]

    def _near(dist: float) -> bool:
        return np.isfinite(dist) and 0.0 <= float(dist) <= float(near_bps)

    if short:
        # short stink asks above: top magnets / sell imbalance with-us
        d_ltf = float(aligned.dist_top_bps[j, ltf])
        d_imb = float(aligned.imb_dist_top_bps[j, ltf])
        with_ltf = bool(aligned.top_active[j, ltf]) and _near(d_ltf)
        with_imb = _near(d_imb) and float(aligned.imb_top_str[j, ltf]) > 0
        htf_agree = any(
            bool(aligned.top_active[j, k]) and _near(float(aligned.dist_top_bps[j, k]))
            for k in htf_ix
        )
        magnet_with = with_ltf or with_imb
        against = bool(aligned.bot_active[j, ltf]) and _near(
            float(aligned.dist_bot_bps[j, ltf])
        )
        book_align = -float(aligned.book_wimb[j])  # ask-heavy helps short fill
        inten = float(aligned.intensity[j, ltf])
        best_dist = d_ltf if np.isfinite(d_ltf) else (
            d_imb if np.isfinite(d_imb) else 1e9
        )
    else:
        d_ltf = float(aligned.dist_bot_bps[j, ltf])
        d_imb = float(aligned.imb_dist_bot_bps[j, ltf])
        with_ltf = bool(aligned.bot_active[j, ltf]) and _near(d_ltf)
        with_imb = _near(d_imb) and float(aligned.imb_bot_str[j, ltf]) > 0
        htf_agree = any(
            bool(aligned.bot_active[j, k])
            and _near(float(aligned.dist_bot_bps[j, k]))
            for k in htf_ix
        )
        magnet_with = with_ltf or with_imb
        against = bool(aligned.top_active[j, ltf]) and _near(
            float(aligned.dist_top_bps[j, ltf])
        )
        book_align = float(aligned.book_wimb[j])  # bid-heavy near long magnet
        inten = float(aligned.intensity[j, ltf])
        best_dist = d_ltf if np.isfinite(d_ltf) else (
            d_imb if np.isfinite(d_imb) else 1e9
        )

    # fill_p in [0,1]: proximity + magnet + book + intensity
    prox = math.exp(-max(best_dist, 0.0) / max(near_bps, 1.0))
    fill_p = 0.15 * prox
    if magnet_with:
        fill_p += 0.35
    if htf_agree:
        fill_p += 0.25  # swing magnet
    if aligned.book_valid[j]:
        fill_p += 0.15 * float(np.clip(book_align, -1.0, 1.0) * 0.5 + 0.5)
    if inten >= 1.5:
        fill_p += 0.10  # accel / burst (tape proxy; not Vision liq)
    if against:
        fill_p *= 0.35
    fill_p = float(np.clip(fill_p, 0.0, 1.0))

    return {
        "fill_p": fill_p,
        "magnet_with_us": bool(magnet_with),
        "htf_agree": bool(htf_agree),
        "against_us": bool(against),
        "best_dist_bps": float(best_dist if np.isfinite(best_dist) else 1e9),
        "book_align": float(book_align),
        "intensity": float(inten),
        "ltf_only": bool(magnet_with and not htf_agree),
        "swing": bool(magnet_with and htf_agree),
    }


def make_ofif_gate(
    by_pair: dict[str, AlignedMtfOfif],
    *,
    skip_below: float = 0.35,
    half_below: float = 0.55,
    require_with_us: bool = True,
    scalp_half: bool = True,
    skip_against: bool = True,
    skip_toxic_burst: bool = False,
    toxic_intensity: float = 2.0,
) -> Callable[[dict[str, Any]], float]:
    """skip / half / full from implied fill_p + swing vs scalp."""

    def _fn(ctx: dict[str, Any]) -> float:
        pair = str(ctx.get("pair") or "")
        j = int(ctx.get("j") or 0)
        side = str(ctx.get("side") or "long")
        al = by_pair.get(pair)
        if al is None or j < 0 or j >= al.dist_bot_bps.shape[0]:
            return 1.0
        feat = implied_fill_features(al, j, side=side)
        if skip_against and feat["against_us"] and not feat["magnet_with_us"]:
            return 0.0
        if skip_toxic_burst and (not feat["magnet_with_us"]) and feat["intensity"] >= toxic_intensity:
            # LTF burst against quote → skip (accel toxic)
            return 0.0
        if require_with_us and not feat["magnet_with_us"] and feat["fill_p"] < skip_below:
            return 0.0
        fp = float(feat["fill_p"])
        if fp < skip_below:
            return 0.0
        if scalp_half and feat["ltf_only"]:
            return 0.5  # scalp: half inventory
        if fp < half_below:
            return 0.5
        return 1.0  # swing / high fill_p

    return _fn


def chain_min(*fns: Callable[[dict[str, Any]], float]) -> Callable[[dict[str, Any]], float]:
    def _fn(ctx: dict[str, Any]) -> float:
        m = 1.0
        for fn in fns:
            m = min(m, float(fn(ctx)))
            if m <= 0.0:
                return 0.0
        return m

    return _fn


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    if cand.get("status") != "ok" or base.get("status") != "ok":
        return {
            "promote": False,
            "net_beats": False,
            "maxdd_beats": False,
            "reason": "missing ok scores",
        }
    c_net = float(cand["net_pnl_usd"])
    b_net = float(base["net_pnl_usd"])
    c_dd = float(cand["max_dd_usd"])
    b_dd = float(base["max_dd_usd"])
    net_ok = c_net > b_net
    dd_ok = c_dd > b_dd
    return {
        "promote": bool(net_ok and dd_ok),
        "net_beats": net_ok,
        "maxdd_beats": dd_ok,
        "holdout_net_candidate": c_net,
        "holdout_net_baseline": b_net,
        "holdout_maxdd_candidate": c_dd,
        "holdout_maxdd_baseline": b_dd,
        "delta_net": c_net - b_net,
        "delta_maxdd": c_dd - b_dd,
        "reason": (
            "holdout net and maxDD beat baseline"
            if (net_ok and dd_ok)
            else "holdout net and/or maxDD does not beat baseline"
        ),
    }


def _run(states, params, *, fill_profile: str, entry_size_mult=None):
    pp = params.with_updates(max_positions=1)
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
        entry_size_mult=entry_size_mult,
    )


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    entry_size_mult=None,
    entry_size_mult_hold=None,
) -> dict[str, Any]:
    """Score train + holdout. Optional separate holdout gate (sliced overlays)."""
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states, fn in (
        ("train", train_st, entry_size_mult),
        ("holdout", hold_st, entry_size_mult_hold if entry_size_mult_hold is not None else entry_size_mult),
    ):
        for fp in FILL_PROFILES:
            res = _run(split_states, params, fill_profile=fp, entry_size_mult=fn)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f}",
                flush=True,
            )
    return {"scores": scores}


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            (cell.get("scores") or {}).get("holdout", {}).get(fp) or {},
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    return cell


def _verdict(cell: dict[str, Any]) -> str:
    if cell.get("is_baseline"):
        return "BASELINE"
    if cell.get("dual_pass"):
        return "USE"
    g = cell.get("gates") or {}
    cal = bool((g.get("calibrated") or {}).get("promote"))
    ll = bool((g.get("live_like") or {}).get("promote"))
    if cal or ll:
        return "SHADOW"
    return "SKIP"


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _live_params():
    p = futures_live_params(equity_usd=100.0)
    return p.with_updates(
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        fee_bps=0.0,
        **ENTRY_PACK,
    )


def build_pair_overlay(pair: str, decision_ts: np.ndarray, mid: np.ndarray) -> tuple[AlignedMtfOfif, dict]:
    bn = pf_binance_symbol(pair)
    print(f"  overlay {pair} → {bn}", flush=True)
    tb = tickstudy.load_or_build_tickbars(bn, TICK_N)
    series = {
        p: build_tape_magnet_series(tb, p, max_zones=OFIF_MAX_ZONES, imb_thresh=IMB_THRESH)
        for p in MTF_PERIODS_M
    }
    book, missing = load_book_depth(bn, TRAIN_START, HOLDOUT_END, ensure=True)
    feats = compute_depth_features(book) if len(book) else None
    aligned = align_mtf_to_pf(series, decision_ts, mid, feats)
    audit = {
        "binance_um": bn,
        "cm_perp": PF_TO_CM_PERP.get(pair),
        "tick_bars": len(tb),
        "book_snapshots": len(book) if book is not None else 0,
        "book_missing_days": missing,
        "mtf_periods_m": list(MTF_PERIODS_M),
        "ofif_source": "trade_time_bars_from_aggTrades_tickbars + compute_ofif_arrays port",
        "tv_ofif_cite": "tv_research/python/src/tv_research/indicators/_ofif.pyx::compute_ofif_arrays",
    }
    return aligned, audit


def liquidation_data_report(symbols: tuple[str, ...]) -> dict[str, Any]:
    """Document CM/UM Vision liquidation availability (no invent)."""
    return {
        "um_liquidationSnapshot": {
            "present_in_mercat_s3": False,
            "present_on_public_vision_sample": False,
            "paths_checked": [
                "s3://mercat-binance-vision/data/futures/um/daily/liquidationSnapshot/",
                "https://data.binance.vision/data/futures/um/daily/liquidationSnapshot/{SYM}/",
            ],
            "note": "All sampled BTCUSDT/ETHUSDT/SOLUSDT days 2024+2026 returned HTTP 404. "
            "forceOrder also 404. UM has aggTrades+bookDepth+klines+trades only in warehouse.",
        },
        "cm_liquidationSnapshot": {
            "present_in_mercat_s3": False,
            "present_on_public_vision": True,
            "path_pattern": (
                "https://data.binance.vision/data/futures/cm/daily/liquidationSnapshot/"
                "{SYM}/{SYM}-liquidationSnapshot-YYYY-MM-DD.zip"
            ),
            "symbols_ok_2024_01_15": [
                "BTCUSD_PERP",
                "ETHUSD_PERP",
                "SOLUSD_PERP",
                "XRPUSD_PERP",
                "ADAUSD_PERP",
                "LINKUSD_PERP",
                "BNBUSD_PERP",
            ],
            "coverage_btc": {
                "2024_H1": "available (sampled weekly OK)",
                "last_observed": "2024-10-14",
                "2025": "404",
                "2026_train_holdout": "404 — cannot join stink arms for this bench window",
            },
            "schema_sample_2024_01_15": [
                "time",
                "side",
                "order_type",
                "time_in_force",
                "original_quantity",
                "price",
                "average_price",
                "order_status",
                "last_fill_quantity",
                "accumulated_fill_quantity",
            ],
            "join_to_pf": {
                "mapping": PF_TO_CM_PERP,
                "usable_for_2026_01_to_04": False,
                "reason": "archives 404 for entire dual-pass window",
            },
        },
        "forceOrder": {"um": False, "cm": False, "note": "not published on Vision paths checked"},
        "accel_proxy_used_instead": {
            "name": "tickbar_volume_intensity",
            "source": "UM aggTrades → 300-tick bars → time-bucket intensity / rolling median",
            "role": "with-us burst boosts fill_p; against-us high intensity can skip (toxic)",
        },
        "cheapest_ingest_path": (
            "1) Mirror CM daily liquidationSnapshot while Vision still hosts historical "
            "2024 files into mercat-binance-vision/data/futures/cm/daily/liquidationSnapshot/. "
            "2) For live/2026+: collect Binance UM !forceOrder@arr WebSocket into ClickHouse "
            "(ms events) — Vision UM liquidationSnapshot is not published. "
            "3) Optional: Binance UM metrics (OI) monthly from data.binance.vision — not in mercat."
        ),
        "pf_symbols_requested": list(symbols),
    }


def write_md(payload: dict[str, Any]) -> None:
    cells = payload["cells"]
    base = next(c for c in cells if c.get("is_baseline"))
    liq = payload["liquidations"]
    lines = [
        "# TV OFIF MTF — trades + book (not candle flow)",
        "",
        f"Generated: `{payload['generated_at']}` · elapsed {payload['elapsed_s']}s",
        "",
        "## Answer: candles vs trades/book",
        "",
        "**Prior bench (`tv_research_bench.py`) used candles / spot-flow EMA — not OFIF.**",
        "It resampled PF 1m `buy_vol`/`sell_vol` into 15m+60m taker-buy EMA gates.",
        "",
        "**tv_research OFIF itself is also OHLC-gap geometry**, not L2:",
        "- Cite: `tv_research/indicators/_ofif.pyx::compute_ofif_arrays`",
        "- Notebook: Turk Shariq 3-bar FVG magnets on Binance USDM **1m klines**",
        "- `flow_vol.py` uses kline `taker_buy_ratio`; tick/book is Phase 4 only",
        "",
        "**This bench:** magnets from **UM aggTrades** (via 300-tick bars → 1m/15m/60m",
        "trade time bars) + OFIF port on those bars + stacked tape-imbalance nodes +",
        "Vision **bookDepth** weighted imbalance → implied `fill_p` → skip/half/full.",
        "MTF is on the **imbalance / magnet series**, not resampled candle flow EMA.",
        "",
        "## Liquidations",
        "",
        "**Direct answer:** **CM = YES** (public Vision historically through ~2024-10-14); "
        "**UM = NO** (404 everywhere probed). Neither is usable for this dual-pass window "
        "(2026-01-01→04-01).",
        "",
        "| market | dataset | mercat S3 | public Vision | usable 2026-01→04 |",
        "|--------|---------|-----------|---------------|-------------------|",
        "| **UM** | `liquidationSnapshot` | **no** (0 objects) | **no** (404 on sampled days 2024+2026) | **no** |",
        "| **UM** | `forceOrder` | no | no (404) | no |",
        "| **CM** | `liquidationSnapshot` | **no** (0 objects) | **yes historically** (~2024-01 → 2024-10-14) | **no** — 404 for 2025–2026 |",
        "| **CM** | `forceOrder` | no | no (404) | no |",
        "",
        "Example present file (historical): "
        "`BTCUSD_PERP-liquidationSnapshot-2024-01-15.zip` (206 rows). "
        "Example missing (this window): "
        "`…/2026-01-15.zip` → HTTP 404 (UM and CM).",
        "",
        "### CM details (yes historically)",
        "",
        f"- Path: `{liq['cm_liquidationSnapshot']['path_pattern']}`",
        f"- Symbols OK on 2024-01-15: `{', '.join(liq['cm_liquidationSnapshot']['symbols_ok_2024_01_15'])}`",
        f"- BTC coverage: `{json.dumps(liq['cm_liquidationSnapshot']['coverage_btc'])}`",
        f"- Schema: `{', '.join(liq['cm_liquidationSnapshot']['schema_sample_2024_01_15'])}`",
        "- Join: `BTCUSD_PERP`↔`PF_XBTUSD` etc. via `PF_TO_CM_PERP` — **blocked for this window**",
        "",
        "### UM details (no)",
        "",
        "- Warehouse daily datasets present: `aggTrades`, `bookDepth`, `klines`, `trades` only",
        "- Public Vision `futures/um/daily/liquidationSnapshot/{SYM}/…zip` → 404 in all probes",
        "",
        "### Accel / reversal proxy in this bench",
        "",
        "Because CM/UM liq archives do not cover train/holdout, the bench uses",
        "**tickbar volume intensity** (aggTrade burst) as an acceleration proxy:",
        "with-us burst raises `fill_p`; optional toxic-burst skip when intensity is high",
        "and magnet is against the quote. This is **not** a liquidation cascade.",
        "",
        f"**Cheapest ingest:** {liq['cheapest_ingest_path']}",
        "",
        "## Evaluation",
        "",
        f"- **Train:** {TRAIN_START} → {TRAIN_END}",
        f"- **Holdout:** {TRAIN_END} → {HOLDOUT_END}",
        f"- **Fill profiles:** {', '.join(FILL_PROFILES)}",
        f"- **Symbols:** {', '.join(payload['symbols'])}",
        f"- **Baseline:** live entry pack + trail +8/−4",
        "",
        f"Baseline holdout: cal `{_fmt_nd((base['scores'].get('holdout') or {}).get('calibrated'))}`, "
        f"ll `{_fmt_nd((base['scores'].get('holdout') or {}).get('live_like'))}`",
        "",
        "## Results",
        "",
        "| label | family | holdout cal | holdout ll | dual | verdict |",
        "|-------|--------|-------------|------------|------|---------|",
    ]
    for c in cells:
        ho = (c.get("scores") or {}).get("holdout") or {}
        lines.append(
            f"| `{c['label']}` | {c.get('family','')} | {_fmt_nd(ho.get('calibrated'))} | "
            f"{_fmt_nd(ho.get('live_like'))} | "
            f"{'Y' if c.get('dual_pass') else ('—' if c.get('is_baseline') else 'N')} | "
            f"**{c.get('verdict','')}** |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"**Promotion bar:** dual-pass holdout net+maxDD vs baseline under calibrated AND live_like.",
            f"**Best candidate:** `{payload.get('best_candidate_label')}` → **{payload.get('best_verdict')}**",
            "",
            payload.get("summary_blurb", ""),
            "",
            "## Run",
            "",
            "```bash",
            "cd /home/dev/dev/lab/stink-quoter",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_ofif_mtf.py",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_ofif_mtf.py --quick",
            "```",
            "",
            "Outputs: `research/out/tv_ofif_mtf.json`, `research/TV_OFIF_MTF.md`.",
            "",
            "**NO LIVE PROMOTE** from this bench alone.",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n")


def run_bench(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF[:3] if quick else DEFAULT_LIVE_PF)
    params = _live_params()
    print(f"=== tv_ofif_mtf ({len(symbols)} pairs) quick={quick} ===", flush=True)

    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close)) if len(bars0) else 1.0

    states = []
    overlays: dict[str, AlignedMtfOfif] = {}
    audits: dict[str, Any] = {}
    for sym in symbols:
        proxy = default_spot_proxy(sym)
        if proxy:
            PF_TO_SPOT[sym] = proxy
        bars, funding = load_pf_dense_bars(
            sym, start=TRAIN_START, end=HOLDOUT_END, spot_flow=True
        )
        st = prepare_fut_pair(
            sym,
            bars,
            funding,
            params,
            spot_pair=proxy,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=btc_mid,
        )
        states.append(st)
        al, audit = build_pair_overlay(sym, np.asarray(st.bars.ts, dtype=np.float64), st.bars.close)
        overlays[sym] = al
        audits[sym] = audit

    train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
    train_ov = {p: al.slice_ts(TRAIN_START, TRAIN_END) for p, al in overlays.items()}
    hold_ov = {p: al.slice_ts(TRAIN_END, HOLDOUT_END) for p, al in overlays.items()}
    # sanity: bar counts must match so ctx['j'] lines up
    for st in train:
        n_ov = int(train_ov[st.pair].ts.size)
        n_bars = len(st.bars)
        if n_ov != n_bars:
            print(f"  WARN train overlay len {n_ov} != bars {n_bars} for {st.pair}", flush=True)
    for st in hold:
        n_ov = int(hold_ov[st.pair].ts.size)
        n_bars = len(st.bars)
        if n_ov != n_bars:
            print(f"  WARN hold overlay len {n_ov} != bars {n_bars} for {st.pair}", flush=True)

    cells: list[dict[str, Any]] = []

    print("\n=== Baseline: live entry pack ===", flush=True)
    baseline = score_cell(train, hold, params)
    baseline.update(
        {
            "label": "baseline_live_entry_pack",
            "family": "baseline",
            "idea": "current live (flow_off, min_depth=0.012, trail +8/-4)",
            "is_baseline": True,
            "verdict": "BASELINE",
        }
    )
    cells.append(baseline)
    base_scores = baseline["scores"]

    def _score_ofif(spec: dict[str, Any], params_=params) -> dict[str, Any]:
        kn = dict(spec["knobs"])
        # trail-only knobs are not gate args
        trail = kn.pop("trail", None)
        _ = trail
        fn_tr = make_ofif_gate(train_ov, **kn)
        fn_ho = make_ofif_gate(hold_ov, **kn)
        cell = score_cell(
            train, hold, params_, entry_size_mult=fn_tr, entry_size_mult_hold=fn_ho
        )
        cell.update(spec)
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        return cell

    # Candidate grid
    candidates: list[dict[str, Any]] = [
        {
            "label": "ofif_fillp_strict",
            "family": "ofif_mtf",
            "idea": "require magnet-with-us; skip<0.35 half<0.55; LTF-only→half (scalp)",
            "knobs": {
                "skip_below": 0.35,
                "half_below": 0.55,
                "require_with_us": True,
                "scalp_half": True,
                "skip_against": True,
            },
        },
        {
            "label": "ofif_fillp_loose",
            "family": "ofif_mtf",
            "idea": "fill_p gate only (no hard with-us); skip 0.25 / half 0.45",
            "knobs": {
                "skip_below": 0.25,
                "half_below": 0.45,
                "require_with_us": False,
                "scalp_half": True,
                "skip_against": True,
            },
        },
        {
            "label": "ofif_htf_swing_only",
            "family": "ofif_mtf",
            "idea": "full only on HTF agree (swing); LTF-only half; else skip",
            "knobs": {
                "skip_below": 0.40,
                "half_below": 0.99,  # force half unless swing bumps fill_p
                "require_with_us": True,
                "scalp_half": True,
                "skip_against": True,
            },
        },
        {
            "label": "ofif_plus_toxic_burst_skip",
            "family": "ofif_mtf_accel",
            "idea": "OFIF fill_p + skip against-us high intensity (liq-cascade proxy)",
            "knobs": {
                "skip_below": 0.35,
                "half_below": 0.55,
                "require_with_us": True,
                "scalp_half": True,
                "skip_against": True,
                "skip_toxic_burst": True,
                "toxic_intensity": 2.0,
            },
        },
    ]
    if quick:
        candidates = candidates[:2]

    for spec in candidates:
        print(f"\n=== {spec['label']} ===", flush=True)
        cells.append(_score_ofif(spec))

    # Optional: OFIF × frozen fee hurdle
    if not quick:
        print("\n=== ofif_x_fee_hurdle ===", flush=True)
        fee = LiveFeeHurdleGate(log_every=False)
        kn = {
            "skip_below": 0.30,
            "half_below": 0.50,
            "require_with_us": True,
            "scalp_half": True,
        }
        fn_tr = chain_min(make_ofif_gate(train_ov, **kn), fee)
        fn_ho = chain_min(make_ofif_gate(hold_ov, **kn), fee)
        cell = score_cell(
            train, hold, params, entry_size_mult=fn_tr, entry_size_mult_hold=fn_ho
        )
        cell.update(
            {
                "label": "ofif_x_fee_hurdle",
                "family": "combo",
                "idea": "OFIF fill_p × frozen live fee hurdle",
                "knobs": {"ofif": "strict-ish", "fee_hurdle": "frozen_entry_pack"},
            }
        )
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        cells.append(cell)

        # Scalp trail stress: shorter trail when we only take LTF (via param overlay cell)
        print("\n=== ofif_scalp_trail_4_2 ===", flush=True)
        scalp_p = params.with_updates(exit_trail_activate_bps=4.0, exit_trail_bps=2.0)
        cells.append(
            _score_ofif(
                {
                    "label": "ofif_scalp_trail_4_2",
                    "family": "ofif_trail",
                    "idea": "OFIF gate + tighter trail +4/-2 (scalp-biased exit)",
                    "knobs": {
                        "skip_below": 0.35,
                        "half_below": 0.55,
                        "require_with_us": True,
                        "scalp_half": False,
                        "trail": [4.0, 2.0],
                    },
                },
                params_=scalp_p,
            )
        )

    scored = [c for c in cells if not c.get("is_baseline")]
    best = None
    if scored:
        def _rk(c):
            cal = ((c.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
            if cal.get("status") != "ok":
                return (float("-inf"), float("-inf"))
            return (float(cal["net_pnl_usd"]), float(cal["max_dd_usd"]))

        best = max(scored, key=_rk)

    liq = liquidation_data_report(symbols)
    dual_any = any(c.get("dual_pass") for c in scored)
    summary = (
        "No candidate clears dual-pass."
        if not dual_any
        else "At least one candidate dual-passes — review before promote."
    )
    if best:
        summary += (
            f" Best holdout cal net={_fmt_nd(((best.get('scores') or {}).get('holdout') or {}).get('calibrated'))} "
            f"verdict={best.get('verdict')}."
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {"train": [TRAIN_START, TRAIN_END], "holdout": [TRAIN_END, HOLDOUT_END]},
        "fill_profiles": list(FILL_PROFILES),
        "symbols": list(symbols),
        "mtf_periods_m": list(MTF_PERIODS_M),
        "construction": {
            "prior_bench": "tv_research_bench.py used candle/spot-flow EMA — NOT OFIF",
            "tv_ofif": "OHLC 3-bar FVG on klines (_ofif.pyx)",
            "this_bench": (
                "UM aggTrades tickbars → 1m/15m/60m trade bars → OFIF port + "
                "stacked imbalance magnets + bookDepth fill_p"
            ),
            "cite": [
                "tv_research/python/src/tv_research/indicators/_ofif.pyx::compute_ofif_arrays",
                "tv_research/python/src/tv_research/indicators/ofif.py::compute_ofif",
                "stink_quoter/strategy/tickbar_profile.py::build_tick_bars",
                "stink_quoter/futures/binance_depth.py::compute_depth_features",
            ],
        },
        "liquidations": liq,
        "pair_audit": audits,
        "baseline": baseline,
        "cells": cells,
        "best_candidate_label": best["label"] if best else None,
        "best_verdict": best.get("verdict") if best else None,
        "summary_blurb": summary,
        "pf_to_binance_um": {s: PF_TO_BINANCE_UM.get(s) for s in symbols},
        "pf_to_cm_perp": {s: PF_TO_CM_PERP.get(s) for s in symbols},
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="3 symbols, fewer candidates")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_bench(quick=bool(args.quick))
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    write_md(payload)
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    print(
        f"BEST={payload.get('best_candidate_label')} verdict={payload.get('best_verdict')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
