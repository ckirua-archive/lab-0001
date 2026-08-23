"""Session / macro market-profile proxies from dense OHLC bars.

Computable from Kraken PF_ 1m charts (+ optional bar volume). Honest limits vs
BitMEX/Bybit footprint charts:

- **Available:** session VWAP ±σ, POC / VAH / VAL from bar-volume histograms,
  rolling macro value area, LVN/HVN nodes, distance-to-value features.
- **Not available on PF_ history:** true 300-tick footprint / salad delta,
  bid/ask volume imbalance inside a bar, TPO letter profiles from CME hours.

Causality: completed prior-session levels are held during the active session;
developing session VWAP uses only bars up to ``i`` (inclusive of that bar's
OHLC — same bar-close decision clock as the rest of the sim).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .profile import build_volume_profile
from .sim import DenseBars

SessionName = Literal["asia", "london", "cme"]

# Non-overlapping UTC session buckets (chart-style Asia / London / CME).
SESSION_BOUNDS: tuple[tuple[SessionName, int, int], ...] = (
    ("asia", 0, 8),
    ("london", 8, 16),
    ("cme", 16, 24),
)

VALUE_AREA_FRAC = 0.70


@dataclass(frozen=True, slots=True)
class MarketProfileSeries:
    """Per-bar market-profile features aligned to ``DenseBars.ts``."""

    session_id: np.ndarray  # int8: 0=asia, 1=london, 2=cme
    session_vwap: np.ndarray
    session_std: np.ndarray
    z_vwap: np.ndarray
    # Prior *completed* session value area (held through the active session).
    poc: np.ndarray
    vah: np.ndarray
    val: np.ndarray
    # Rolling macro value area (lookback_m bars, refreshed every refresh_m).
    macro_poc: np.ndarray
    macro_vah: np.ndarray
    macro_val: np.ndarray
    # Nearest LVN below (long) / above (short) mid from rolling profile.
    lvn_below: np.ndarray
    lvn_above: np.ndarray
    # Position vs prior session VA: -1 below VAL, 0 in value, +1 above VAH.
    va_pos: np.ndarray
    # Same vs macro VA.
    macro_va_pos: np.ndarray


def session_id_from_ts(ts: np.ndarray) -> np.ndarray:
    """Map unix seconds → session id 0/1/2 (asia/london/cme)."""
    hours = ((np.asarray(ts, dtype=np.int64) % 86400) // 3600).astype(np.int64)
    out = np.full(hours.shape, 2, dtype=np.int8)  # default CME
    out[hours < 8] = 0
    out[(hours >= 8) & (hours < 16)] = 1
    return out


def session_key(ts: np.ndarray) -> np.ndarray:
    """Monotonic session key: day_index * 3 + session_id."""
    t = np.asarray(ts, dtype=np.int64)
    day = t // 86400
    sid = session_id_from_ts(t).astype(np.int64)
    return day * 3 + sid


def _typical_price(bars: DenseBars) -> np.ndarray:
    return (bars.high + bars.low + bars.close) / 3.0


def _bar_volume(bars: DenseBars) -> np.ndarray:
    """Prefer total aggressor flow; fall back to OHLC volume."""
    flow = np.asarray(bars.sell_vol, dtype=np.float64) + np.asarray(
        bars.buy_vol, dtype=np.float64
    )
    vol = np.asarray(bars.volume, dtype=np.float64)
    out = np.where(flow > 0, flow, vol)
    return np.where(np.isfinite(out) & (out > 0), out, 1e-12)


def value_area_from_profile(
    prices: np.ndarray,
    volumes: np.ndarray,
    *,
    bin_size: float,
    va_frac: float = VALUE_AREA_FRAC,
) -> tuple[float, float, float]:
    """Return ``(poc, vah, val)`` from a price/volume sample; NaNs if empty."""
    px = np.asarray(prices, dtype=np.float64)
    vol = np.asarray(volumes, dtype=np.float64)
    ok = np.isfinite(px) & np.isfinite(vol) & (vol > 0)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    px = px[ok]
    vol = vol[ok]
    bs = float(max(bin_size, 1e-9))
    prof = build_volume_profile(px, vol, bin_size=bs, top_hvn=1)
    if prof.bin_centers.size == 0 or float(prof.volume.sum()) <= 0:
        return float("nan"), float("nan"), float("nan")
    poc_i = int(np.argmax(prof.volume))
    poc = float(prof.bin_centers[poc_i])
    target = float(va_frac) * float(prof.volume.sum())
    covered = float(prof.volume[poc_i])
    lo = hi = poc_i
    n = int(prof.volume.size)
    while covered < target and (lo > 0 or hi < n - 1):
        left = float(prof.volume[lo - 1]) if lo > 0 else -1.0
        right = float(prof.volume[hi + 1]) if hi < n - 1 else -1.0
        if right >= left:
            hi += 1
            covered += float(prof.volume[hi])
        else:
            lo -= 1
            covered += float(prof.volume[lo])
    vah = float(prof.bin_centers[hi])
    val = float(prof.bin_centers[lo])
    if vah < val:
        vah, val = val, vah
    return poc, vah, val


def _adaptive_bin_size(prices: np.ndarray, *, floor: float = 1.0) -> float:
    px = np.asarray(prices, dtype=np.float64)
    px = px[np.isfinite(px)]
    if px.size < 8:
        return max(floor, 50.0)
    rng = float(np.nanpercentile(px, 95) - np.nanpercentile(px, 5))
    # ~40 bins across the body of the range.
    return max(floor, rng / 40.0)


def compute_session_vwap_z(bars: DenseBars) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Developing session VWAP, volume-weighted std proxy, and z-score of close."""
    n = len(bars)
    vwap = np.full(n, np.nan, dtype=np.float64)
    std = np.full(n, np.nan, dtype=np.float64)
    z = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return vwap, std, z

    typ = _typical_price(bars)
    vol = _bar_volume(bars)
    keys = session_key(bars.ts)
    # Group-wise expanding VWAP via reset at session boundaries.
    pv = typ * vol
    # Identify session starts
    starts = np.empty(n, dtype=bool)
    starts[0] = True
    starts[1:] = keys[1:] != keys[:-1]

    # Cumsums within each session via subtraction of pre-start totals.
    c_pv = np.cumsum(pv)
    c_v = np.cumsum(vol)
    c_pv2 = np.cumsum(pv * typ)  # for second moment of typical

    # At each bar, session base is the cumsum just before session start.
    base_pv = np.zeros(n, dtype=np.float64)
    base_v = np.zeros(n, dtype=np.float64)
    base_pv2 = np.zeros(n, dtype=np.float64)
    last_base_pv = last_base_v = last_base_pv2 = 0.0
    for i in range(n):
        if starts[i]:
            last_base_pv = c_pv[i - 1] if i > 0 else 0.0
            last_base_v = c_v[i - 1] if i > 0 else 0.0
            last_base_pv2 = c_pv2[i - 1] if i > 0 else 0.0
        base_pv[i] = last_base_pv
        base_v[i] = last_base_v
        base_pv2[i] = last_base_pv2

    sum_pv = c_pv - base_pv
    sum_v = c_v - base_v
    sum_pv2 = c_pv2 - base_pv2
    good = sum_v > 0
    vwap[good] = sum_pv[good] / sum_v[good]
    # Volume-weighted variance of typical around VWAP.
    # E[x^2] ≈ sum(typ^2 * vol)/sum(vol); var = E[x^2] - vwap^2
    mean_sq = np.zeros(n, dtype=np.float64)
    mean_sq[good] = sum_pv2[good] / sum_v[good]
    var = np.maximum(mean_sq - vwap * vwap, 0.0)
    std[good] = np.sqrt(var[good])
    # Floor std so z is defined early in session.
    mid = np.asarray(bars.close, dtype=np.float64)
    floor = np.where(np.isfinite(vwap) & (vwap > 0), vwap * 5e-5, 1.0)
    std_f = np.where(np.isfinite(std) & (std > floor), std, floor)
    ok = np.isfinite(mid) & np.isfinite(vwap) & (std_f > 0)
    z[ok] = (mid[ok] - vwap[ok]) / std_f[ok]
    return vwap, std_f, z


def _fill_prior_session_va(
    bars: DenseBars,
    *,
    va_frac: float = VALUE_AREA_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prior completed session POC/VAH/VAL held through the active session."""
    n = len(bars)
    poc = np.full(n, np.nan, dtype=np.float64)
    vah = np.full(n, np.nan, dtype=np.float64)
    val = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return poc, vah, val

    typ = _typical_price(bars)
    vol = _bar_volume(bars)
    keys = session_key(bars.ts)
    # Session segments as [start, end)
    boundaries = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    prev_poc = prev_vah = prev_val = float("nan")
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        poc[s:e] = prev_poc
        vah[s:e] = prev_vah
        val[s:e] = prev_val
        bs = _adaptive_bin_size(typ[s:e])
        p, h, l = value_area_from_profile(typ[s:e], vol[s:e], bin_size=bs, va_frac=va_frac)
        prev_poc, prev_vah, prev_val = p, h, l
    return poc, vah, val


def _rolling_macro_va(
    bars: DenseBars,
    *,
    lookback_m: int = 1440,
    refresh_m: int = 60,
    va_frac: float = VALUE_AREA_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling macro POC/VAH/VAL (refreshed every ``refresh_m`` bars)."""
    n = len(bars)
    poc = np.full(n, np.nan, dtype=np.float64)
    vah = np.full(n, np.nan, dtype=np.float64)
    val = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return poc, vah, val
    typ = _typical_price(bars)
    vol = _bar_volume(bars)
    lb = max(32, int(lookback_m))
    step = max(1, int(refresh_m))
    cur_p = cur_h = cur_l = float("nan")
    for i in range(n):
        if i >= lb and (i == lb or (i - lb) % step == 0):
            a = i - lb
            b = i  # exclusive of current bar → causal
            bs = _adaptive_bin_size(typ[a:b])
            cur_p, cur_h, cur_l = value_area_from_profile(
                typ[a:b], vol[a:b], bin_size=bs, va_frac=va_frac
            )
        poc[i] = cur_p
        vah[i] = cur_h
        val[i] = cur_l
    return poc, vah, val


def _rolling_lvn_levels(
    bars: DenseBars,
    *,
    lookback_m: int = 240,
    refresh_m: int = 30,
    top_hvn: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest LVN below / above close from a rolling 1m volume profile."""
    n = len(bars)
    below = np.full(n, np.nan, dtype=np.float64)
    above = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return below, above
    typ = _typical_price(bars)
    vol = _bar_volume(bars)
    close = np.asarray(bars.close, dtype=np.float64)
    lb = max(32, int(lookback_m))
    step = max(1, int(refresh_m))
    cur_b = cur_a = float("nan")
    for i in range(n):
        if i >= lb and (i == lb or (i - lb) % step == 0):
            a = i - lb
            b = i
            bs = _adaptive_bin_size(typ[a:b])
            prof = build_volume_profile(
                typ[a:b], vol[a:b], bin_size=bs, top_hvn=int(top_hvn)
            )
            c = close[i - 1] if i > 0 else close[i]
            cur_b = cur_a = float("nan")
            if prof.lvn_idx.size and np.isfinite(c):
                lv = prof.bin_centers[prof.lvn_idx]
                lo = lv[lv < c]
                hi = lv[lv > c]
                if lo.size:
                    cur_b = float(np.max(lo))
                if hi.size:
                    cur_a = float(np.min(hi))
        below[i] = cur_b
        above[i] = cur_a
    return below, above


def _va_position(close: np.ndarray, vah: np.ndarray, val: np.ndarray) -> np.ndarray:
    out = np.zeros(len(close), dtype=np.int8)
    ok = np.isfinite(close) & np.isfinite(vah) & np.isfinite(val)
    out[ok & (close < val)] = -1
    out[ok & (close > vah)] = 1
    return out


def compute_market_profile(
    bars: DenseBars,
    *,
    macro_lookback_m: int = 1440,
    macro_refresh_m: int = 60,
    lvn_lookback_m: int = 240,
    lvn_refresh_m: int = 30,
    va_frac: float = VALUE_AREA_FRAC,
) -> MarketProfileSeries:
    """Build causal market-profile feature series for one dense bar stream."""
    n = len(bars)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int8)
        return MarketProfileSeries(zi, z, z, z, z, z, z, z, z, z, z, z, zi, zi)

    sid = session_id_from_ts(bars.ts)
    vwap, std, z = compute_session_vwap_z(bars)
    poc, vah, val = _fill_prior_session_va(bars, va_frac=va_frac)
    mp, mh, ml = _rolling_macro_va(
        bars,
        lookback_m=macro_lookback_m,
        refresh_m=macro_refresh_m,
        va_frac=va_frac,
    )
    lvn_b, lvn_a = _rolling_lvn_levels(
        bars, lookback_m=lvn_lookback_m, refresh_m=lvn_refresh_m
    )
    close = np.asarray(bars.close, dtype=np.float64)
    return MarketProfileSeries(
        session_id=sid,
        session_vwap=vwap,
        session_std=std,
        z_vwap=z,
        poc=poc,
        vah=vah,
        val=val,
        macro_poc=mp,
        macro_vah=mh,
        macro_val=ml,
        lvn_below=lvn_b,
        lvn_above=lvn_a,
        va_pos=_va_position(close, vah, val),
        macro_va_pos=_va_position(close, mh, ml),
    )


def compute_mp_placement_limits(
    bars: DenseBars,
    mp: MarketProfileSeries,
    *,
    mode: str,
    ref_high: np.ndarray,
    ref_low: np.ndarray,
    min_depth: float,
    max_depth: float,
    offset_bps: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Buy / sell limit series from MP structure (NaN = no arm that bar).

    Modes
    -----
    - ``val_offset``: long at prior VAL*(1-off); short at prior VAH*(1+off)
    - ``macro_val_offset``: same using macro VA
    - ``lvn_outside_va``: LVN below VAL (long) / above VAH (short)
    - ``lvn_outside_macro``: LVN outside macro VA
    """
    n = len(bars)
    long_lim = np.full(n, np.nan, dtype=np.float64)
    short_lim = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return long_lim, short_lim

    close = np.asarray(bars.close, dtype=np.float64)
    rh = np.asarray(ref_high, dtype=np.float64)
    rl = np.asarray(ref_low, dtype=np.float64)
    off = float(offset_bps) * 1e-4
    mode_l = mode.lower().strip()
    dmin = float(min_depth)
    dmax = float(max_depth)

    if mode_l in ("val_offset", "session_val"):
        buy_anchor = mp.val * (1.0 - off)
        sell_anchor = mp.vah * (1.0 + off)
    elif mode_l in ("macro_val_offset", "macro_val"):
        buy_anchor = mp.macro_val * (1.0 - off)
        sell_anchor = mp.macro_vah * (1.0 + off)
    elif mode_l in ("lvn_outside_va", "lvn_va"):
        buy_anchor = np.where(
            np.isfinite(mp.lvn_below) & np.isfinite(mp.val) & (mp.lvn_below <= mp.val),
            mp.lvn_below,
            np.nan,
        )
        sell_anchor = np.where(
            np.isfinite(mp.lvn_above) & np.isfinite(mp.vah) & (mp.lvn_above >= mp.vah),
            mp.lvn_above,
            np.nan,
        )
    elif mode_l in ("lvn_outside_macro", "lvn_macro"):
        buy_anchor = np.where(
            np.isfinite(mp.lvn_below)
            & np.isfinite(mp.macro_val)
            & (mp.lvn_below <= mp.macro_val),
            mp.lvn_below,
            np.nan,
        )
        sell_anchor = np.where(
            np.isfinite(mp.lvn_above)
            & np.isfinite(mp.macro_vah)
            & (mp.lvn_above >= mp.macro_vah),
            mp.lvn_above,
            np.nan,
        )
    elif mode_l in ("poc_depth", "at_poc"):
        # Place at POC only if it sits in the depth band vs ref high/low.
        buy_anchor = mp.poc.copy()
        sell_anchor = mp.poc.copy()
    else:
        raise ValueError(f"unknown mp placement mode: {mode!r}")

    for i in range(n):
        c = close[i]
        if not np.isfinite(c) or c <= 0:
            continue
        # Long band vs ref_high
        rhi = rh[i]
        if np.isfinite(rhi) and rhi > 0:
            lo = rhi * (1.0 - dmax)
            hi = rhi * (1.0 - dmin)
            cand = buy_anchor[i]
            if np.isfinite(cand) and lo <= cand <= hi and cand < c:
                long_lim[i] = float(cand)
        # Short band vs ref_low
        rlo = rl[i]
        if np.isfinite(rlo) and rlo > 0:
            lo = rlo * (1.0 + dmin)
            hi = rlo * (1.0 + dmax)
            cand = sell_anchor[i]
            if np.isfinite(cand) and lo <= cand <= hi and cand > c:
                short_lim[i] = float(cand)

    return long_lim, short_lim


def mp_arm_ok(
    mp: MarketProfileSeries,
    j: int,
    *,
    side: str,
    rule: str,
    z_min: float = 1.0,
) -> bool:
    """Arm filter using market-profile features at bar ``j``."""
    if j < 0 or j >= len(mp.z_vwap):
        return False
    side_l = str(side).lower().strip()
    is_short = side_l.startswith("s")
    rule_l = rule.lower().strip()
    z = float(mp.z_vwap[j]) if np.isfinite(mp.z_vwap[j]) else 0.0
    va = int(mp.va_pos[j])
    mva = int(mp.macro_va_pos[j])

    if rule_l in ("outside_va", "session_outside"):
        return (va == 1) if is_short else (va == -1)
    if rule_l in ("outside_macro", "macro_outside"):
        return (mva == 1) if is_short else (mva == -1)
    if rule_l in ("outside_either",):
        if is_short:
            return va == 1 or mva == 1
        return va == -1 or mva == -1
    if rule_l in ("outside_both",):
        if is_short:
            return va == 1 and mva == 1
        return va == -1 and mva == -1
    if rule_l in ("vwap_away", "abs_z"):
        return abs(z) >= float(z_min)
    if rule_l in ("vwap_directional", "z_dir"):
        return (z >= float(z_min)) if is_short else (z <= -float(z_min))
    if rule_l in ("in_value_skip", "skip_in_va"):
        # Arm only when *not* inside prior session value.
        return va != 0
    if rule_l in ("lvn_aligned",):
        # Require a nearby LVN on the stink side of the book.
        if is_short:
            return np.isfinite(mp.lvn_above[j])
        return np.isfinite(mp.lvn_below[j])
    if rule_l in ("pass", "none", "off"):
        return True
    raise ValueError(f"unknown mp arm rule: {rule!r}")
