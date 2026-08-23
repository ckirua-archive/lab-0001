"""Signed quote skew from inventory + survivor signals (STRATEGY_SPEC §2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import StrategyParams


def signal_h4(mid: float, vwap_ref: float, vwap_std: float, z_ref: float) -> float:
    """VWAP-z reversion lean; positive → bid lean."""
    if not (np.isfinite(mid) and np.isfinite(vwap_ref) and np.isfinite(vwap_std) and vwap_std > 0.0):
        return 0.0
    if z_ref <= 0.0:
        return 0.0
    z = (mid - vwap_ref) / vwap_std
    return float(np.clip(-z / z_ref, -1.0, 1.0))


def signal_h5(mid: float, zone_mid: float, h5_bps: float) -> float:
    """Lean toward nearest untested zone; 0 if zone non-finite or band ≤ 0."""
    if not (np.isfinite(mid) and np.isfinite(zone_mid) and mid > 0.0 and h5_bps > 0.0):
        return 0.0
    band = h5_bps * 1e-4
    return float(np.clip((zone_mid - mid) / mid / band, -1.0, 1.0))


def signal_fade(fade_sign: float, strength: float = 1.0) -> float:
    """H11 / H8 fade: sign ∈ {-1,0,+1}, strength clipped to [0, 1]."""
    s = float(np.sign(fade_sign)) if np.isfinite(fade_sign) else 0.0
    mag = float(np.clip(strength, 0.0, 1.0)) if np.isfinite(strength) else 0.0
    return s * mag


def signal_depth(depth_imbalance: float, depth_ref: float) -> float:
    """Book imbalance lean; + → bid-heavy → bid lean."""
    if not np.isfinite(depth_imbalance) or depth_ref <= 0.0:
        return 0.0
    return float(np.clip(depth_imbalance / depth_ref, -1.0, 1.0))


@dataclass(frozen=True, slots=True)
class SkewResult:
    skew: float
    skew_raw: float
    skew_side: int
    skew_mult: float
    inventory_norm: float
    components: dict[str, float]


def compute_skew(
    *,
    inventory: float,
    mid: float,
    vwap_ref: float,
    vwap_std: float,
    zone_mid: float = float("nan"),
    h11_fade_sign: float = 0.0,
    h11_strength: float = 1.0,
    h8_fade_sign: float = 0.0,
    h8_strength: float = 1.0,
    depth_imbalance: float = 0.0,
    soft_boost_active: bool = False,
    params: StrategyParams | None = None,
) -> SkewResult:
    """``skew = κ_inv * inv_norm + Σ κ_s * signal_s``, then cap."""
    p = params or StrategyParams()
    active = p.active_ids()
    max_pos = p.max_pos if p.max_pos > 0.0 else 1.0
    inv_norm = float(inventory) / max_pos

    kappa_inv = p.kappa_inv * (p.soft_boost if soft_boost_active else 1.0)
    components: dict[str, float] = {"inventory": kappa_inv * inv_norm}
    raw = components["inventory"]

    s4 = signal_h4(mid, vwap_ref, vwap_std, p.z_ref) if "H4" in active else 0.0
    if "H4" in active:
        components["H4"] = p.kappa_h4 * s4
        raw += components["H4"]

    s5 = signal_h5(mid, zone_mid, p.h5_bps) if "H5" in active else 0.0
    if "H5" in active:
        components["H5"] = p.kappa_h5 * s5
        raw += components["H5"]

    s11 = signal_fade(h11_fade_sign, h11_strength) if "H11" in active else 0.0
    if "H11" in active:
        components["H11"] = p.kappa_h11 * s11
        raw += components["H11"]

    s8 = signal_fade(h8_fade_sign, h8_strength) if "H8" in active else 0.0
    if "H8" in active:
        components["H8"] = p.kappa_h8 * s8
        raw += components["H8"]

    sd = signal_depth(depth_imbalance, p.depth_ref) if "DEPTH" in active else 0.0
    if "DEPTH" in active:
        components["DEPTH"] = p.kappa_depth * sd
        raw += components["DEPTH"]

    skew = float(np.clip(raw, -p.skew_cap, p.skew_cap))
    if skew > 0.0:
        side = 1
    elif skew < 0.0:
        side = -1
    else:
        side = 0

    if p.skew_cap > 0.0:
        skew_mult = 1.0 + abs(skew) / p.skew_cap * (p.skew_mult_max - 1.0)
    else:
        skew_mult = 1.0

    return SkewResult(
        skew=skew,
        skew_raw=float(raw),
        skew_side=side,
        skew_mult=float(skew_mult),
        inventory_norm=inv_norm,
        components=components,
    )


__all__ = [
    "SkewResult",
    "compute_skew",
    "signal_depth",
    "signal_fade",
    "signal_h4",
    "signal_h5",
]
