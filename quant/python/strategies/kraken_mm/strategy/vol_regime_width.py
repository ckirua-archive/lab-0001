"""v11 vol-regime width: high-σ step-behind (fee floor kept).

Research arm ``v11_vol_regime_width`` (MM model search). LIVE is off unless
``KRAKEN_MM_VOL_REGIME_WIDTH=1``. High σ/VOL_REF → worsen quotes by 1 tick
(or 1 bp); low σ stays blunt join. Never tightens inside the fee floor.

Env (aliases match research knobs):
  KRAKEN_MM_VOL_REGIME_WIDTH / VOL_REGIME_WIDTH
  KRAKEN_MM_VOL_REF_BPS / VOL_REF_BPS          (default 4.0)
  KRAKEN_MM_VOL_REGIME_HI / VOL_REGIME_HI      (default 1.35)
  KRAKEN_MM_VOL_REGIME_LO / VOL_REGIME_LO      (default 0.75)
  KRAKEN_MM_VOL_LOOKBACK_S / VOL_LOOKBACK_S    (default 180)
"""

from __future__ import annotations

import math
import os
import statistics
from collections import Counter, deque
from dataclasses import replace
from typing import Any

BP = 1e-4

DEFAULT_VOL_LOOKBACK_S = 180.0
DEFAULT_VOL_REF_BPS = 4.0
DEFAULT_VOL_REGIME_HI = 1.35
DEFAULT_VOL_REGIME_LO = 0.75


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(*names: str, default: float) -> float:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return default


def vol_regime_width_enabled() -> bool:
    return _env_bool("KRAKEN_MM_VOL_REGIME_WIDTH", False) or _env_bool(
        "VOL_REGIME_WIDTH", False
    )


def vol_ref_bps() -> float:
    return max(
        1e-9,
        _env_float(
            "KRAKEN_MM_VOL_REF_BPS",
            "VOL_REF_BPS",
            default=DEFAULT_VOL_REF_BPS,
        ),
    )


def vol_regime_hi() -> float:
    return max(
        0.0,
        _env_float(
            "KRAKEN_MM_VOL_REGIME_HI",
            "VOL_REGIME_HI",
            default=DEFAULT_VOL_REGIME_HI,
        ),
    )


def vol_regime_lo() -> float:
    return max(
        0.0,
        _env_float(
            "KRAKEN_MM_VOL_REGIME_LO",
            "VOL_REGIME_LO",
            default=DEFAULT_VOL_REGIME_LO,
        ),
    )


def vol_lookback_s() -> float:
    return max(
        30.0,
        _env_float(
            "KRAKEN_MM_VOL_LOOKBACK_S",
            "VOL_LOOKBACK_S",
            default=DEFAULT_VOL_LOOKBACK_S,
        ),
    )


class TrailingVol:
    """Causal trailing mid-return volatility in bps per √minute."""

    def __init__(self, lookback_s: float | None = None) -> None:
        self.lookback_s = float(
            lookback_s if lookback_s is not None else vol_lookback_s()
        )
        self._pts: deque[tuple[float, float]] = deque()

    def push(self, ts: float, mid: float) -> None:
        if mid is None or not math.isfinite(float(mid)) or float(mid) <= 0:
            return
        if ts is None or not math.isfinite(float(ts)):
            return
        self._pts.append((float(ts), float(mid)))
        cut = float(ts) - self.lookback_s
        while self._pts and self._pts[0][0] < cut:
            self._pts.popleft()

    def sigma_bps_per_sqrt_min(self) -> float | None:
        if len(self._pts) < 12:
            return None
        samples: list[tuple[float, float]] = []
        last_t = -1e18
        for t, p in self._pts:
            if t - last_t >= 4.5:
                samples.append((t, p))
                last_t = t
        if len(samples) < 8:
            return None
        rets: list[float] = []
        for i in range(1, len(samples)):
            t0, p0 = samples[i - 1]
            t1, p1 = samples[i]
            dt = t1 - t0
            if dt <= 0 or p0 <= 0:
                continue
            r_bps = (p1 - p0) / p0 * 1e4
            rets.append(r_bps / math.sqrt(dt / 60.0))
        if len(rets) < 5:
            return None
        return float(statistics.pstdev(rets))


def apply_vol_regime_width(
    intent: Any,
    *,
    sigma: float | None,
    mid: float,
    tick: float,
    ref_bps: float | None = None,
    regime_hi: float | None = None,
    regime_lo: float | None = None,
) -> tuple[Any, dict[str, int | float]]:
    """High σ → step behind 1 tick (fee-honest widen). Low σ → keep blunt join."""
    counts: Counter[str] = Counter()
    meta: dict[str, int | float] = {}
    if sigma is None or not math.isfinite(float(sigma)):
        return intent, dict(counts)
    if mid is None or not math.isfinite(float(mid)) or float(mid) <= 0:
        return intent, dict(counts)
    if tick is None or not math.isfinite(float(tick)) or float(tick) <= 0:
        return intent, dict(counts)

    ref = float(ref_bps if ref_bps is not None else vol_ref_bps())
    hi = float(regime_hi if regime_hi is not None else vol_regime_hi())
    lo = float(regime_lo if regime_lo is not None else vol_regime_lo())
    ratio = float(sigma) / max(ref, 1e-9)
    meta["sigma_bps"] = float(sigma)
    meta["vol_ratio"] = ratio

    if ratio < hi:
        if ratio <= lo:
            counts["vol_regime_tight_ok"] += 1
        return intent, {**dict(counts), **meta}

    # Worsen only: push bids down / asks up by max(tick, 1bp).
    step = max(float(tick), float(mid) * 1.0 * BP)
    out_b = []
    for ly in getattr(intent, "bids", []) or []:
        if getattr(ly, "reduce_only", False):
            out_b.append(ly)
        else:
            out_b.append(replace(ly, price=float(ly.price) - step))
            counts["vol_widen"] += 1
    out_a = []
    for ly in getattr(intent, "asks", []) or []:
        if getattr(ly, "reduce_only", False):
            out_a.append(ly)
        else:
            out_a.append(replace(ly, price=float(ly.price) + step))
            counts["vol_widen"] += 1
    intent.bids = out_b
    intent.asks = out_a
    prev = str(getattr(intent, "reason", "") or "")
    intent.reason = f"{prev}+vol_regime" if prev else "vol_regime"
    counts["vol_regime_widen"] += 1
    return intent, {**dict(counts), **meta}


__all__ = [
    "TrailingVol",
    "apply_vol_regime_width",
    "vol_lookback_s",
    "vol_ref_bps",
    "vol_regime_hi",
    "vol_regime_lo",
    "vol_regime_width_enabled",
]
