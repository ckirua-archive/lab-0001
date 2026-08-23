"""Short-side LVN / below-HVN placement (mirror of spot buy stinks)."""

from __future__ import annotations

import numpy as np

from stink_quoter.strategy.bars import InfoBars
from stink_quoter.strategy.profile import (
    VolumeProfile,
    atr_bin_size,
    profile_from_info_bars,
)


def _rolling_min(a: np.ndarray, w: int) -> np.ndarray:
    from collections import deque

    out = np.full(len(a), np.nan, dtype=np.float64)
    dq: deque[int] = deque()
    for i, x in enumerate(a):
        while dq and a[dq[-1]] >= x:
            dq.pop()
        dq.append(i)
        while dq[0] <= i - w:
            dq.popleft()
        if i >= w - 1:
            out[i] = a[dq[0]]
    return out


def _pick_lvn_above(
    profile: VolumeProfile, *, close: float, lo: float, hi: float
) -> float:
    centers = profile.bin_centers
    idx = profile.lvn_idx
    if idx.size == 0:
        mask = (centers > close) & (centers >= lo) & (centers <= hi)
        if not mask.any():
            return float("nan")
        thin = np.flatnonzero(mask)
        j = thin[int(np.argmin(profile.volume[thin]))]
        return float(centers[j])
    cands = centers[idx]
    ok = (cands > close) & (cands >= lo) & (cands <= hi)
    if not ok.any():
        return float("nan")
    # Prefer LVN nearest to market (lowest price still above spot).
    return float(np.min(cands[ok]))


def _pick_poc_above(
    profile: VolumeProfile, *, close: float, lo: float, hi: float
) -> float:
    from stink_quoter.strategy.profile import _poc_bin_px

    poc = _poc_bin_px(profile)
    if np.isfinite(poc) and poc > close and lo <= poc <= hi:
        return float(poc)
    return float("nan")


def pick_short_stink_limit_tagged(
    profile: VolumeProfile,
    *,
    close: float,
    mode: str,
    min_px: float,
    max_px: float,
    above_hvn_offset_bps: float = 5.0,
) -> tuple[float, str]:
    """Offer limit above market; return ``(px, placement_tag)``."""
    if profile.bin_centers.size == 0 or not np.isfinite(close):
        return float("nan"), ""
    mode_l = mode.lower().strip()
    lo = float(min_px)
    hi = float(max_px)
    if hi < lo:
        return float("nan"), ""
    centers = profile.bin_centers

    if mode_l == "poc":
        px = _pick_poc_above(profile, close=close, lo=lo, hi=hi)
        return (px, "poc") if np.isfinite(px) else (float("nan"), "")

    if mode_l in ("poc_or_lvn", "poc_lvn"):
        px = _pick_poc_above(profile, close=close, lo=lo, hi=hi)
        if np.isfinite(px):
            return px, "poc"
        px = _pick_lvn_above(profile, close=close, lo=lo, hi=hi)
        return (px, "lvn") if np.isfinite(px) else (float("nan"), "")

    if mode_l == "lvn":
        px = _pick_lvn_above(profile, close=close, lo=lo, hi=hi)
        return (px, "lvn") if np.isfinite(px) else (float("nan"), "")

    if mode_l in ("below_hvn", "hvn", "above_hvn", "below-hvn"):
        # For shorts: rest just *above* HVN resistance.
        idx = profile.hvn_idx
        if idx.size == 0:
            return float("nan"), ""
        hvn_px = centers[idx]
        off = float(above_hvn_offset_bps) * 1e-4
        limits = hvn_px * (1.0 + off)
        ok = (limits > close) & (limits >= lo) & (limits <= hi) & (hvn_px > close)
        if not ok.any():
            return float("nan"), ""
        return float(np.min(limits[ok])), "below_hvn"

    raise ValueError(f"unknown short placement mode: {mode!r}")


def pick_short_stink_limit(
    profile: VolumeProfile,
    *,
    close: float,
    mode: str,
    min_px: float,
    max_px: float,
    above_hvn_offset_bps: float = 5.0,
) -> float:
    """Offer limit above market inside ``[min_px, max_px]``."""
    px, _tag = pick_short_stink_limit_tagged(
        profile,
        close=close,
        mode=mode,
        min_px=min_px,
        max_px=max_px,
        above_hvn_offset_bps=above_hvn_offset_bps,
    )
    return px


def compute_short_profile_limits(
    info: InfoBars,
    decision_ts: np.ndarray,
    close: np.ndarray,
    ref_low: np.ndarray,
    *,
    mode: str,
    lookback_bars: int,
    bin_size: float | None = None,
    bin_mode: str = "fixed",
    atr_mult: float = 0.25,
    top_hvn: int = 3,
    min_depth: float = 0.01,
    max_depth: float = 0.03,
    above_hvn_offset_bps: float = 5.0,
    ref_lookback_bars: int = 15,
) -> np.ndarray:
    """Candidate sell limits aligned to decision bars (NaN = no level).

    Depth band vs ``ref_low``: ``limit ∈ [ref*(1+min_depth), ref*(1+max_depth)]``
    and ``limit > close``.
    """
    n = int(decision_ts.shape[0])
    out = np.full(n, np.nan, dtype=np.float64)
    n_ib = len(info)
    if n_ib == 0 or n == 0:
        return out

    lb = max(1, int(lookback_bars))
    fixed_bs = float(bin_size) if bin_size is not None else 50.0
    use_atr = bin_mode.lower().strip() == "atr"
    raw = np.full(n_ib, np.nan, dtype=np.float64)
    ib_ref = _rolling_min(info.low, max(1, int(ref_lookback_bars)))
    min_ie = max(lb, max(8, lb // 4))

    for ie in range(min_ie, n_ib + 1):
        i = ie - 1
        cl = float(info.close[i])
        ref = float(ib_ref[i]) if np.isfinite(ib_ref[i]) else cl
        if not np.isfinite(cl) or not np.isfinite(ref) or ref <= 0:
            continue
        band_lo = ref * (1.0 + float(min_depth))
        band_hi = ref * (1.0 + float(max_depth))
        if use_atr:
            bs = atr_bin_size(info, lb, mult=atr_mult)
        else:
            bs = fixed_bs
        prof = profile_from_info_bars(
            info, ie, lookback_bars=lb, bin_size=bs, top_hvn=top_hvn
        )
        raw[i] = pick_short_stink_limit(
            prof,
            close=cl,
            mode=mode,
            min_px=min(band_lo, cl * 1.001),
            max_px=band_hi * 1.02,
            above_hvn_offset_bps=above_hvn_offset_bps,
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
        ref = float(ref_low[i])
        cl = float(close[i])
        if not np.isfinite(ref) or ref <= 0 or not np.isfinite(cl):
            continue
        band_lo = ref * (1.0 + float(min_depth))
        band_hi = ref * (1.0 + float(max_depth))
        if band_hi < band_lo:
            continue
        if L > cl and band_lo <= L <= band_hi:
            out[i] = L
    return out


def rolling_min_low(low: np.ndarray, lookback: int) -> np.ndarray:
    return _rolling_min(low, max(1, int(lookback)))
