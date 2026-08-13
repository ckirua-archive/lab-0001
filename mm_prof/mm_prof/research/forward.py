"""Forward mid / return / cost helpers (NumPy vectorized)."""

from __future__ import annotations

import numpy as np

# Fixed BTCUSDT perpetual haircut used across hypotheses (documented in RESULTS).
DEFAULT_COST_BPS = 1.0  # one-way half-spread proxy
DEFAULT_ROUNDTRIP_BPS = 2.0


def mid_at_or_after(ts: np.ndarray, px: np.ndarray, t: np.ndarray | int | float) -> np.ndarray:
    """First trade price with trade_ts >= t (NaN if past end)."""
    t_arr = np.asarray(t, dtype=np.int64)
    scalar = t_arr.ndim == 0
    if scalar:
        t_arr = t_arr.reshape(1)
    idx = np.searchsorted(ts, t_arr, side="left")
    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    ok = idx < ts.shape[0]
    out[ok] = px[idx[ok]]
    return out[0] if scalar else out


def mid_before(ts: np.ndarray, px: np.ndarray, t: np.ndarray | int | float) -> np.ndarray:
    """Last trade price with trade_ts < t (NaN if none)."""
    t_arr = np.asarray(t, dtype=np.int64)
    scalar = t_arr.ndim == 0
    if scalar:
        t_arr = t_arr.reshape(1)
    idx = np.searchsorted(ts, t_arr, side="left") - 1
    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    ok = idx >= 0
    out[ok] = px[idx[ok]]
    return out[0] if scalar else out


def forward_return(
    ts: np.ndarray,
    px: np.ndarray,
    t0: np.ndarray,
    horizon_us: int,
) -> np.ndarray:
    m0 = mid_at_or_after(ts, px, t0)
    m1 = mid_at_or_after(ts, px, t0.astype(np.int64) + int(horizon_us))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (m1 - m0) / m0


def signed_reversion(r: np.ndarray, sign_away: np.ndarray) -> np.ndarray:
    """Positive when price moves opposite to sign_away (toward anchor)."""
    return -r * np.sign(sign_away)


def window_aggressor_imbalance(
    ts: np.ndarray,
    qty: np.ndarray,
    side: np.ndarray,
    t0: np.ndarray,
    horizon_us: int,
) -> np.ndarray:
    """Net aggressor imbalance Σ(side*qty)/Σ(qty) in [t0, t0+H)."""
    t0 = np.asarray(t0, dtype=np.int64)
    out = np.full(t0.shape, np.nan, dtype=np.float64)
    left = np.searchsorted(ts, t0, side="left")
    right = np.searchsorted(ts, t0 + int(horizon_us), side="left")
    for i in range(t0.shape[0]):
        a, b = int(left[i]), int(right[i])
        if b <= a:
            continue
        q = qty[a:b]
        s = side[a:b].astype(np.float64)
        den = q.sum()
        if den <= 0:
            continue
        out[i] = (s * q).sum() / den
    return out


def window_range_frac(
    ts: np.ndarray,
    px: np.ndarray,
    t0: np.ndarray,
    horizon_us: int,
) -> np.ndarray:
    """(max-min)/mid0 over [t0, t0+H)."""
    t0 = np.asarray(t0, dtype=np.int64)
    out = np.full(t0.shape, np.nan, dtype=np.float64)
    left = np.searchsorted(ts, t0, side="left")
    right = np.searchsorted(ts, t0 + int(horizon_us), side="left")
    m0 = mid_at_or_after(ts, px, t0)
    for i in range(t0.shape[0]):
        a, b = int(left[i]), int(right[i])
        if b <= a or not np.isfinite(m0[i]) or m0[i] <= 0:
            continue
        lo = px[a:b].min()
        hi = px[a:b].max()
        out[i] = (hi - lo) / m0[i]
    return out


def realized_vol(
    ts: np.ndarray,
    px: np.ndarray,
    t0: np.ndarray,
    horizon_us: int,
    step_us: int = 60_000_000,
) -> np.ndarray:
    """Sqrt sum of squared step returns over horizon (step default 1 min)."""
    t0 = np.asarray(t0, dtype=np.int64)
    out = np.full(t0.shape, np.nan, dtype=np.float64)
    n_steps = max(int(horizon_us // step_us), 1)
    for i in range(t0.shape[0]):
        times = t0[i] + np.arange(n_steps + 1, dtype=np.int64) * int(step_us)
        mids = mid_at_or_after(ts, px, times)
        if np.any(~np.isfinite(mids)):
            # drop incomplete path
            finite = np.isfinite(mids)
            if finite.sum() < 2:
                continue
            mids = mids[finite]
        with np.errstate(invalid="ignore", divide="ignore"):
            rets = np.diff(mids) / mids[:-1]
        rets = rets[np.isfinite(rets)]
        if rets.size == 0:
            continue
        out[i] = float(np.sqrt(np.sum(rets * rets)))
    return out


def cost_haircut_return(edge: np.ndarray, roundtrip_bps: float = DEFAULT_ROUNDTRIP_BPS) -> np.ndarray:
    """Subtract round-trip cost from a signed edge return series."""
    return edge - (roundtrip_bps * 1e-4)


MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
}


def horizon_us(label: str) -> int:
    if label not in MINUTES:
        raise KeyError(label)
    return int(MINUTES[label] * 60 * 1_000_000)


def event_grid(ts_min: int, ts_max: int, step_us: int) -> np.ndarray:
    if ts_max <= ts_min or step_us <= 0:
        return np.empty(0, dtype=np.int64)
    start = ((ts_min + step_us - 1) // step_us) * step_us
    if start >= ts_max:
        return np.empty(0, dtype=np.int64)
    return np.arange(start, ts_max, step_us, dtype=np.int64)
