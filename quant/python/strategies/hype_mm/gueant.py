"""Guéant / AS intensity helpers (from auto-research Dealing_with_the_Inventory_Risk).

Uses Prop. 3 Gaussian closed-form in bps space where kappa is the lab per-bp fill
intensity. A is a dimensionless intensity scale (not exchange raw arrival);
treat as a tunable arm knob, not a BTC copy.
"""

from __future__ import annotations

import math


def intensity_half_spread_bps(*, kappa: float, gamma: float) -> float:
    k = float(kappa)
    g = float(gamma)
    if not math.isfinite(k) or k <= 0.0:
        return 0.0
    if not math.isfinite(g) or g <= 0.0:
        return 1.0 / k
    out = (1.0 / g) * math.log1p(g / k)
    return out if math.isfinite(out) else 0.0


def gueant_approx_skew_bps(
    *,
    kappa: float,
    gamma: float,
    sigma: float,
    A: float,
) -> float:
    """Prop. 3 inventory skew scale (bps) when kappa is per-bp."""
    k = float(kappa)
    g = float(gamma)
    sig = float(sigma)
    a = float(A)
    if not (math.isfinite(k) and k > 0 and math.isfinite(g) and g > 0):
        return 0.0
    if not (math.isfinite(sig) and sig > 0 and math.isfinite(a) and a > 0):
        return 0.0
    ratio = (1.0 + g / k) ** (1.0 + k / g)
    raw = math.sqrt((sig * sig * g) / (2.0 * k * a) * ratio)
    if not math.isfinite(raw):
        return 0.0
    return float(min(20.0, max(0.0, raw)))


def gueant_half_and_inv_skew_bps(
    *,
    q_norm: float,
    kappa: float,
    gamma: float,
    sigma: float = 0.8,
    A: float = 1.0,
) -> tuple[float, float]:
    """Return (half_bps, inventory_skew_bps).

    q_norm in [-1, 1] (position / soft capacity). Positive inventory ->
    negative skew (center down) to invite sells.
    """
    reservation = intensity_half_spread_bps(kappa=kappa, gamma=gamma)
    skew = gueant_approx_skew_bps(kappa=kappa, gamma=gamma, sigma=sigma, A=A)
    q = max(-1.0, min(1.0, float(q_norm)))
    half = reservation + 0.5 * skew
    inv_skew = -q * skew
    return float(half), float(inv_skew)
