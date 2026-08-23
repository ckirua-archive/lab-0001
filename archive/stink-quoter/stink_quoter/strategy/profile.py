"""Volume-profile HVN / LVN helpers for stink placement (NumPy-first).

Builds a price histogram from a rolling window of information bars (tick or
volume), then labels:

- **HVN** — high-volume nodes: local maxima (acceptance / support-resistance)
- **LVN** — low-volume nodes: local minima / thin bins between HVNs (air pockets)

Placement modes (buy stinks below market):
- ``lvn`` — rest near an LVN below spot (thin air → price can travel to you)
- ``below_hvn`` — rest just below an HVN support (fill if acceptance breaks)
- ``poc`` — rest at the point of control (max-volume bin) when inside the depth band
- ``poc_or_lvn`` — prefer POC, else nearest LVN (OFIF-gap-like thin node)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bars import InfoBars


@dataclass(frozen=True, slots=True)
class VolumeProfile:
    """Discrete volume-by-price histogram."""

    bin_centers: np.ndarray  # float64
    bin_edges: np.ndarray
    volume: np.ndarray  # float64, same len as centers
    hvn_idx: np.ndarray  # int64 indices into centers
    lvn_idx: np.ndarray  # int64


def atr_bin_size(info: InfoBars, lookback: int, *, mult: float = 0.25) -> float:
    """ATR-like bin width from recent info-bar ranges."""
    n = len(info)
    if n == 0:
        return 50.0
    lo = max(0, n - int(lookback))
    rng = info.high[lo:n] - info.low[lo:n]
    atr = float(np.mean(rng)) if rng.size else 50.0
    return max(atr * float(mult), 1.0)


def _local_maxima(y: np.ndarray) -> np.ndarray:
    """Indices i where y[i] > y[i-1] and y[i] >= y[i+1] (strict left)."""
    if y.size < 3:
        if y.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.array([int(np.argmax(y))], dtype=np.int64)
    left = y[1:-1] > y[:-2]
    right = y[1:-1] >= y[2:]
    idx = np.flatnonzero(left & right) + 1
    if idx.size == 0:
        return np.array([int(np.argmax(y))], dtype=np.int64)
    return idx.astype(np.int64)


def _local_minima(y: np.ndarray) -> np.ndarray:
    if y.size < 3:
        if y.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.array([int(np.argmin(y))], dtype=np.int64)
    left = y[1:-1] < y[:-2]
    right = y[1:-1] <= y[2:]
    idx = np.flatnonzero(left & right) + 1
    if idx.size == 0:
        return np.array([int(np.argmin(y))], dtype=np.int64)
    return idx.astype(np.int64)


def build_volume_profile(
    prices: np.ndarray,
    volumes: np.ndarray,
    *,
    bin_size: float,
    top_hvn: int = 3,
    price_min: float | None = None,
    price_max: float | None = None,
) -> VolumeProfile:
    """Histogram volume by price; tag top HVNs and intervening LVNs."""
    px = np.asarray(prices, dtype=np.float64)
    vol = np.asarray(volumes, dtype=np.float64)
    bs = float(bin_size)
    if bs <= 0:
        raise ValueError("bin_size must be > 0")
    if px.size == 0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int64)
        return VolumeProfile(z, z, z, zi, zi)

    p0 = float(np.min(px) if price_min is None else price_min)
    p1 = float(np.max(px) if price_max is None else price_max)
    if not np.isfinite(p0) or not np.isfinite(p1) or p1 < p0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int64)
        return VolumeProfile(z, z, z, zi, zi)

    # Pad one bin on each side so edge extrema are meaningful.
    lo = np.floor(p0 / bs) * bs - bs
    hi = np.ceil(p1 / bs) * bs + bs
    edges = np.arange(lo, hi + bs * 0.5, bs, dtype=np.float64)
    if edges.size < 2:
        edges = np.array([lo, lo + bs], dtype=np.float64)
    hist, edges = np.histogram(px, bins=edges, weights=vol)
    centers = 0.5 * (edges[:-1] + edges[1:])

    peaks = _local_maxima(hist)
    if peaks.size:
        # Keep the strongest volume peaks.
        order = np.argsort(hist[peaks])[::-1]
        peaks = peaks[order[: max(1, int(top_hvn))]]
        peaks = np.sort(peaks)

    # LVNs: local minima, plus thinnest bin between consecutive HVNs.
    mins = _local_minima(hist)
    between: list[int] = []
    if peaks.size >= 2:
        for a, b in zip(peaks[:-1], peaks[1:]):
            if b <= a + 1:
                continue
            seg = hist[a + 1 : b]
            if seg.size:
                between.append(int(a + 1 + int(np.argmin(seg))))
    lvn = np.unique(np.concatenate([mins, np.asarray(between, dtype=np.int64)]))
    # Drop LVNs that coincide with HVNs.
    if peaks.size and lvn.size:
        lvn = np.setdiff1d(lvn, peaks, assume_unique=False)

    return VolumeProfile(
        bin_centers=centers,
        bin_edges=edges,
        volume=hist.astype(np.float64),
        hvn_idx=peaks.astype(np.int64),
        lvn_idx=lvn.astype(np.int64),
    )


def profile_from_info_bars(
    info: InfoBars,
    i_end: int,
    *,
    lookback_bars: int,
    bin_size: float,
    top_hvn: int = 3,
) -> VolumeProfile:
    """Profile from info bars ``(i_end - lookback, i_end]`` (i_end exclusive)."""
    n = len(info)
    end = int(np.clip(i_end, 0, n))
    start = max(0, end - int(lookback_bars))
    if end <= start:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int64)
        return VolumeProfile(z, z, z, zi, zi)
    return build_volume_profile(
        info.typical[start:end],
        info.volume[start:end],
        bin_size=bin_size,
        top_hvn=top_hvn,
    )


def pick_hvn_above(
    profile: VolumeProfile,
    *,
    fill_px: float,
    min_bps: float = 5.0,
    max_bps: float = 80.0,
) -> float:
    """Nearest HVN price strictly above ``fill_px`` within a bps band.

    Used as a mean-revert take-profit (acceptance) target after a stink fill.
    Returns NaN if no qualifying HVN.
    """
    if profile.bin_centers.size == 0 or not np.isfinite(fill_px) or fill_px <= 0:
        return float("nan")
    idx = profile.hvn_idx
    if idx.size == 0:
        return float("nan")
    hvn_px = profile.bin_centers[idx]
    lo = float(fill_px) * (1.0 + float(min_bps) * 1e-4)
    hi = float(fill_px) * (1.0 + float(max_bps) * 1e-4)
    ok = (hvn_px >= lo) & (hvn_px <= hi)
    if not ok.any():
        return float("nan")
    # Nearest acceptance above fill.
    return float(np.min(hvn_px[ok]))


def _poc_bin_px(profile: VolumeProfile) -> float:
    """Point of control = center of the max-volume bin."""
    if profile.bin_centers.size == 0 or profile.volume.size == 0:
        return float("nan")
    return float(profile.bin_centers[int(np.argmax(profile.volume))])


def _pick_lvn_below(
    profile: VolumeProfile, *, close: float, lo: float, hi: float
) -> float:
    centers = profile.bin_centers
    idx = profile.lvn_idx
    if idx.size == 0:
        mask = (centers < close) & (centers >= lo) & (centers <= hi)
        if not mask.any():
            return float("nan")
        thin = np.flatnonzero(mask)
        j = thin[int(np.argmin(profile.volume[thin]))]
        return float(centers[j])
    cands = centers[idx]
    ok = (cands < close) & (cands >= lo) & (cands <= hi)
    if not ok.any():
        return float("nan")
    # Prefer LVN nearest to market (highest price still below spot).
    return float(np.max(cands[ok]))


def _pick_poc_below(
    profile: VolumeProfile, *, close: float, lo: float, hi: float
) -> float:
    poc = _poc_bin_px(profile)
    if np.isfinite(poc) and poc < close and lo <= poc <= hi:
        return float(poc)
    return float("nan")


def pick_stink_limit_tagged(
    profile: VolumeProfile,
    *,
    close: float,
    mode: str,
    min_px: float,
    max_px: float,
    below_hvn_offset_bps: float = 5.0,
) -> tuple[float, str]:
    """Choose a buy limit; return ``(px, placement_tag)`` (tag empty when NaN)."""
    if profile.bin_centers.size == 0 or not np.isfinite(close):
        return float("nan"), ""
    mode_l = mode.lower().strip()
    lo = float(min_px)
    hi = float(max_px)
    if hi < lo:
        return float("nan"), ""

    centers = profile.bin_centers

    if mode_l == "poc":
        px = _pick_poc_below(profile, close=close, lo=lo, hi=hi)
        return (px, "poc") if np.isfinite(px) else (float("nan"), "")

    if mode_l in ("poc_or_lvn", "poc_lvn"):
        px = _pick_poc_below(profile, close=close, lo=lo, hi=hi)
        if np.isfinite(px):
            return px, "poc"
        px = _pick_lvn_below(profile, close=close, lo=lo, hi=hi)
        return (px, "lvn") if np.isfinite(px) else (float("nan"), "")

    if mode_l == "lvn":
        px = _pick_lvn_below(profile, close=close, lo=lo, hi=hi)
        return (px, "lvn") if np.isfinite(px) else (float("nan"), "")

    if mode_l in ("below_hvn", "hvn", "below-hvn"):
        idx = profile.hvn_idx
        if idx.size == 0:
            return float("nan"), ""
        hvn_px = centers[idx]
        off = float(below_hvn_offset_bps) * 1e-4
        # Rest just below HVN support.
        limits = hvn_px * (1.0 - off)
        ok = (limits < close) & (limits >= lo) & (limits <= hi) & (hvn_px < close)
        if not ok.any():
            return float("nan"), ""
        # Nearest support below market → highest qualifying limit.
        return float(np.max(limits[ok])), "below_hvn"

    raise ValueError(f"unknown placement mode: {mode!r}")


def pick_stink_limit(
    profile: VolumeProfile,
    *,
    close: float,
    mode: str,
    min_px: float,
    max_px: float,
    below_hvn_offset_bps: float = 5.0,
) -> float:
    """Choose a buy limit from HVN/LVN/POC structure below ``close``.

    Returns NaN if no candidate lies in ``[min_px, max_px]`` with price < close.
    """
    px, _tag = pick_stink_limit_tagged(
        profile,
        close=close,
        mode=mode,
        min_px=min_px,
        max_px=max_px,
        below_hvn_offset_bps=below_hvn_offset_bps,
    )
    return px


def compute_hvn_levels(
    info: InfoBars,
    decision_ts: np.ndarray,
    *,
    lookback_bars: int,
    bin_size: float | None = None,
    bin_mode: str = "fixed",
    atr_mult: float = 0.25,
    top_hvn: int = 3,
) -> np.ndarray:
    """Per-decision-bar HVN prices, shape ``(n, top_hvn)``, ascending, NaN-padded.

    Profiles update on completed info bars and are mapped onto the decision clock
    (same causality as ``compute_profile_limits``).
    """
    n = int(decision_ts.shape[0])
    k = max(1, int(top_hvn))
    out = np.full((n, k), np.nan, dtype=np.float64)
    n_ib = len(info)
    if n_ib == 0 or n == 0:
        return out

    lb = max(1, int(lookback_bars))
    fixed_bs = float(bin_size) if bin_size is not None else 50.0
    use_atr = bin_mode.lower().strip() == "atr"
    raw = np.full((n_ib, k), np.nan, dtype=np.float64)
    min_ie = max(lb, max(8, lb // 4))

    for ie in range(min_ie, n_ib + 1):
        i = ie - 1
        if use_atr:
            bs = atr_bin_size(info, lb, mult=atr_mult)
        else:
            bs = fixed_bs
        prof = profile_from_info_bars(
            info, ie, lookback_bars=lb, bin_size=bs, top_hvn=k
        )
        if prof.hvn_idx.size == 0:
            continue
        levels = np.sort(prof.bin_centers[prof.hvn_idx].astype(np.float64))
        n_lev = min(k, int(levels.size))
        raw[i, :n_lev] = levels[:n_lev]

    end_ts = np.asarray(info.end_ts, dtype=np.float64)
    ib_ix = np.searchsorted(end_ts, np.asarray(decision_ts, dtype=np.float64), side="right") - 1
    valid = ib_ix >= 0
    out[valid] = raw[ib_ix[valid]]
    return out


def tp_from_hvn_levels(
    levels_row: np.ndarray,
    fill_px: float,
    *,
    min_bps: float = 5.0,
    max_bps: float = 80.0,
) -> float:
    """Pick nearest HVN above ``fill_px`` from a precomputed levels row."""
    if levels_row is None or not np.isfinite(fill_px) or fill_px <= 0:
        return float("nan")
    lev = np.asarray(levels_row, dtype=np.float64)
    lev = lev[np.isfinite(lev)]
    if lev.size == 0:
        return float("nan")
    lo = float(fill_px) * (1.0 + float(min_bps) * 1e-4)
    hi = float(fill_px) * (1.0 + float(max_bps) * 1e-4)
    ok = (lev >= lo) & (lev <= hi)
    if not ok.any():
        return float("nan")
    return float(np.min(lev[ok]))


def _rolling_max(a: np.ndarray, w: int) -> np.ndarray:
    from collections import deque

    out = np.full(len(a), np.nan, dtype=np.float64)
    dq: deque[int] = deque()
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        while dq[0] <= i - w:
            dq.popleft()
        if i >= w - 1:
            out[i] = a[dq[0]]
    return out


def compute_profile_limits(
    info: InfoBars,
    decision_ts: np.ndarray,
    close: np.ndarray,
    ref_high: np.ndarray,
    *,
    mode: str,
    lookback_bars: int,
    bin_size: float | None = None,
    bin_mode: str = "fixed",
    atr_mult: float = 0.25,
    top_hvn: int = 3,
    min_depth: float = 0.01,
    max_depth: float = 0.03,
    below_hvn_offset_bps: float = 5.0,
    ref_lookback_bars: int = 15,
) -> np.ndarray:
    """Candidate buy limits aligned to decision bars (NaN = no level).

    Profiles are evaluated once per completed info bar (cheap), then mapped
    onto the decision clock. Depth band uses decision-bar ``ref_high``:
    ``limit ∈ [ref*(1-max_depth), ref*(1-min_depth)]`` and ``limit < close``.
    """
    n = int(decision_ts.shape[0])
    out = np.full(n, np.nan, dtype=np.float64)
    n_ib = len(info)
    if n_ib == 0 or n == 0:
        return out

    lb = max(1, int(lookback_bars))
    fixed_bs = float(bin_size) if bin_size is not None else 50.0
    use_atr = bin_mode.lower().strip() == "atr"

    # Raw profile picks at each info-bar end (before decision-time depth clamp).
    raw = np.full(n_ib, np.nan, dtype=np.float64)
    # Local ref/close proxies on the info-bar clock for an initial band filter.
    ib_ref = _rolling_max(info.high, max(1, int(ref_lookback_bars)))
    min_ie = max(lb, max(8, lb // 4))

    for ie in range(min_ie, n_ib + 1):
        i = ie - 1
        cl = float(info.close[i])
        ref = float(ib_ref[i]) if np.isfinite(ib_ref[i]) else cl
        if not np.isfinite(cl) or not np.isfinite(ref) or ref <= 0:
            continue
        band_lo = ref * (1.0 - float(max_depth))
        band_hi = ref * (1.0 - float(min_depth))
        if use_atr:
            bs = atr_bin_size(info, lb, mult=atr_mult)
        else:
            bs = fixed_bs
        prof = profile_from_info_bars(
            info, ie, lookback_bars=lb, bin_size=bs, top_hvn=top_hvn
        )
        # Wide band here; decision-time clamp applied below.
        raw[i] = pick_stink_limit(
            prof,
            close=cl,
            mode=mode,
            min_px=band_lo * 0.98,
            max_px=max(band_hi, cl * 0.999),
            below_hvn_offset_bps=below_hvn_offset_bps,
        )

    end_ts = np.asarray(info.end_ts, dtype=np.float64)
    ib_ix = np.searchsorted(end_ts, np.asarray(decision_ts, dtype=np.float64), side="right") - 1
    valid = ib_ix >= 0
    cand = np.full(n, np.nan, dtype=np.float64)
    cand[valid] = raw[ib_ix[valid]]

    for i in range(n):
        L = cand[i]
        if not np.isfinite(L):
            continue
        ref = float(ref_high[i])
        cl = float(close[i])
        if not np.isfinite(ref) or ref <= 0 or not np.isfinite(cl):
            continue
        band_lo = ref * (1.0 - float(max_depth))
        band_hi = ref * (1.0 - float(min_depth))
        if band_hi < band_lo:
            continue
        if L < cl and band_lo <= L <= band_hi:
            out[i] = L
    return out
