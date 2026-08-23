"""VA-line make / mid-exit helpers (tick-bar or 1m MarketProfileSeries).

Place bids at VAL and offers at VAH; take (or trail-from) a mid target:
``(VAL+VAH)/2``, session VWAP, or POC. Inventory skew leans flatten quotes
toward mid when net inventory is non-zero (sim hook on FutPairState).
"""

from __future__ import annotations

import numpy as np

from stink_quoter.strategy.market_profile import MarketProfileSeries


def mid_target_series(
    mp: MarketProfileSeries,
    *,
    mid_kind: str,
    va_source: str = "session",
) -> np.ndarray:
    """Absolute mid/TP price series aligned to ``mp``."""
    kind = mid_kind.lower().strip()
    src = va_source.lower().strip()
    if src in ("macro", "m"):
        vah = mp.macro_vah
        val = mp.macro_val
        poc = mp.macro_poc
    else:
        vah = mp.vah
        val = mp.val
        poc = mp.poc

    if kind in ("va_mid", "va", "mid", "eq"):
        out = 0.5 * (vah + val)
        out = np.where(np.isfinite(vah) & np.isfinite(val), out, np.nan)
        return out.astype(np.float64)
    if kind in ("vwap", "session_vwap"):
        return np.asarray(mp.session_vwap, dtype=np.float64).copy()
    if kind in ("poc", "eq_poc"):
        return np.asarray(poc, dtype=np.float64).copy()
    raise ValueError(f"unknown mid_kind: {mid_kind!r}")


def compute_va_line_limits(
    close: np.ndarray,
    mp: MarketProfileSeries,
    *,
    va_source: str = "session",
    offset_bps: float = 0.0,
    max_depth: float = 0.08,
    min_depth: float = 0.0,
    one_sided: bool = False,
    ref_high: np.ndarray | None = None,
    ref_low: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rest long at VAL and short at VAH (optional outside-value arm only).

    Depth band is vs ref_high / ref_low when provided; otherwise vs close.
    ``one_sided``: long only when below value (va_pos=-1); short only above (1).
    """
    n = int(close.shape[0])
    long_lim = np.full(n, np.nan, dtype=np.float64)
    short_lim = np.full(n, np.nan, dtype=np.float64)
    src = va_source.lower().strip()
    if src in ("macro", "m"):
        vah = mp.macro_vah
        val = mp.macro_val
        va_pos = mp.macro_va_pos
    else:
        vah = mp.vah
        val = mp.val
        va_pos = mp.va_pos

    off = float(offset_bps) * 1e-4
    dmin = float(min_depth)
    dmax = float(max_depth)
    rh = ref_high if ref_high is not None else close
    rl = ref_low if ref_low is not None else close

    for i in range(n):
        c = float(close[i])
        if not np.isfinite(c) or c <= 0.0:
            continue
        if not (one_sided and int(va_pos[i]) != -1):
            v = float(val[i]) if np.isfinite(val[i]) else float("nan")
            if np.isfinite(v):
                buy = v * (1.0 - off)
                rhi = float(rh[i]) if np.isfinite(rh[i]) and rh[i] > 0 else c
                depth = (rhi - buy) / rhi if rhi > 0 else float("nan")
                if (
                    np.isfinite(depth)
                    and dmin <= depth <= dmax
                    and buy < c
                    and buy > 0
                ):
                    long_lim[i] = buy
        if not (one_sided and int(va_pos[i]) != 1):
            h = float(vah[i]) if np.isfinite(vah[i]) else float("nan")
            if np.isfinite(h):
                sell = h * (1.0 + off)
                rlo = float(rl[i]) if np.isfinite(rl[i]) and rl[i] > 0 else c
                depth = (sell - rlo) / rlo if rlo > 0 else float("nan")
                if (
                    np.isfinite(depth)
                    and dmin <= depth <= dmax
                    and sell > c
                    and sell > 0
                ):
                    short_lim[i] = sell
    return long_lim, short_lim


def lean_limits_toward_mid(
    flat_long: np.ndarray,
    flat_short: np.ndarray,
    mid: np.ndarray,
    close: np.ndarray,
    *,
    lean_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Inventory-flatten quotes: blend VA line toward mid (more aggressive)."""
    frac = float(np.clip(lean_frac, 0.0, 1.0))
    lean_long = np.full_like(flat_long, np.nan, dtype=np.float64)
    lean_short = np.full_like(flat_short, np.nan, dtype=np.float64)
    for i in range(len(close)):
        c = float(close[i])
        m = float(mid[i]) if np.isfinite(mid[i]) else float("nan")
        if np.isfinite(flat_long[i]) and np.isfinite(m):
            # Short inventory → lean bids up toward mid (still below close).
            px = (1.0 - frac) * float(flat_long[i]) + frac * m
            if px < c:
                lean_long[i] = px
        if np.isfinite(flat_short[i]) and np.isfinite(m):
            px = (1.0 - frac) * float(flat_short[i]) + frac * m
            if px > c:
                lean_short[i] = px
    return lean_long, lean_short


__all__ = [
    "compute_va_line_limits",
    "lean_limits_toward_mid",
    "mid_target_series",
]
