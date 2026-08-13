"""Avellaneda–Stoikov style inventory sizing + reservation skew (research).

Hot-path math is numba/numpy. The sim consumes ``InventoryPolicy`` via
``run_futures_backtest(..., inventory=...)``.

Inventory ``q`` is signed open notional in clip units:
    q = Σ(± size_i * fill_px_i) / clip_usd
with hard cap ``|q| ≤ q_max``. At ``q=0`` size mult = 1 (live clip).

Size (asymmetric exponential)::
    long/bid  ∝ exp(−κ·q)   # shrink when long
    short/ask ∝ exp(+κ·q)   # shrink when short
clipped to ``[size_floor, size_cap]`` (default cap 1 → never oversize vs live).

Reservation / depth skew (gamma)::
    depth' = depth * (1 ± γ·q/q_max)
so when long, bids deepen / asks lean closer (flatten preference).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

SkewMode = Literal["off", "depth", "skip", "both"]


@dataclass(frozen=True, slots=True)
class InventoryPolicy:
    """Research inventory controller for futures stink packs.

    Parameters
    ----------
    kappa :
        Exponential inventory sensitivity for size.
    gamma :
        Reservation / depth-skew strength (0 = size-only).
    q_max :
        Hard |q| cap in clip units.
    clip_usd :
        Notional of one clip (``q=1``). ``None`` → use ``params.max_notional``.
    size_floor / size_cap :
        Clamp on size multiplier. Cap defaults to 1.0 so max clip ≈ live at q=0.
    skip_same_side :
        When True, refuse same-side arms once ``|q| ≥ skip_same_side_q``.
    apply_size / apply_skew :
        Toggle exponential sizing and depth reservation independently.
    """

    kappa: float = 1.0
    gamma: float = 0.5
    q_max: float = 1.0
    clip_usd: float | None = None
    size_floor: float = 0.05
    size_cap: float = 1.0
    skip_same_side: bool = True
    skip_same_side_q: float = 0.15
    apply_size: bool = True
    apply_skew: bool = True

    def __post_init__(self) -> None:
        if float(self.kappa) < 0.0:
            raise ValueError("kappa must be ≥ 0")
        if float(self.gamma) < 0.0:
            raise ValueError("gamma must be ≥ 0")
        if float(self.q_max) <= 0.0:
            raise ValueError("q_max must be > 0")
        if not (0.0 <= float(self.size_floor) <= float(self.size_cap)):
            raise ValueError("need 0 ≤ size_floor ≤ size_cap")
        if float(self.size_cap) <= 0.0:
            raise ValueError("size_cap must be > 0")
        if self.clip_usd is not None and float(self.clip_usd) <= 0.0:
            raise ValueError("clip_usd must be > 0 when set")

    def resolve_clip_usd(self, max_notional: float | None) -> float:
        if self.clip_usd is not None and float(self.clip_usd) > 0.0:
            return float(self.clip_usd)
        if max_notional is not None and float(max_notional) > 0.0:
            return float(max_notional)
        return 40.0

    def size_mult(self, *, side: str, q: float) -> float:
        if not self.apply_size:
            return 1.0
        is_long = str(side).lower().startswith("l")
        return float(
            inv_size_mult(
                is_long,
                float(q),
                float(self.kappa),
                float(self.size_floor),
                float(self.size_cap),
            )
        )

    def depth_mult(self, *, side: str, q: float) -> float:
        if not self.apply_skew or float(self.gamma) <= 0.0:
            return 1.0
        is_long = str(side).lower().startswith("l")
        return float(
            inv_depth_mult(is_long, float(q), float(self.q_max), float(self.gamma))
        )

    def allow_side(self, *, side: str, q: float) -> bool:
        if not self.skip_same_side:
            return True
        is_long = str(side).lower().startswith("l")
        return bool(
            inv_allow_side(
                is_long,
                float(q),
                float(self.skip_same_side_q),
            )
        )

    def room_clips(self, *, side: str, q: float) -> float:
        """Remaining clip units that can be added on ``side`` under ``q_max``."""
        is_long = str(side).lower().startswith("l")
        return float(inv_room_clips(is_long, float(q), float(self.q_max)))

    def skew_limit(
        self,
        *,
        side: str,
        q: float,
        limit: float,
        ref: float,
        mid: float,
        depth: float,
        min_depth: float = 0.0,
        max_depth: float = 1.0,
    ) -> tuple[float, float]:
        """Return (limit', depth') after reservation skew. Unchanged if skew off."""
        dm = self.depth_mult(side=side, q=q)
        if abs(dm - 1.0) < 1e-15:
            return float(limit), float(depth)
        is_long = str(side).lower().startswith("l")
        new_depth, new_limit = inv_skew_limit(
            is_long,
            float(ref),
            float(mid),
            float(depth),
            float(dm),
            float(min_depth),
            float(max_depth),
        )
        return float(new_limit), float(new_depth)


@njit(cache=True)
def inv_size_mult(
    side_is_long: bool,
    q: float,
    kappa: float,
    size_floor: float,
    size_cap: float,
) -> float:
    if kappa <= 0.0:
        return min(size_cap, max(size_floor, 1.0))
    if side_is_long:
        m = np.exp(-kappa * q)
    else:
        m = np.exp(kappa * q)
    if m < size_floor:
        return 0.0
    if m > size_cap:
        return size_cap
    return m


@njit(cache=True)
def inv_depth_mult(side_is_long: bool, q: float, q_max: float, gamma: float) -> float:
    """Depth multiplier: >1 deeper, <1 closer to mid."""
    if gamma <= 0.0 or q_max <= 0.0:
        return 1.0
    u = q / q_max
    # Clamp inventory signal so depth stays sane.
    if u > 1.0:
        u = 1.0
    elif u < -1.0:
        u = -1.0
    if side_is_long:
        # Long inventory → deeper bids; short inventory → closer bids.
        return 1.0 + gamma * u
    # Long inventory → closer asks (flatten); short inventory → deeper asks.
    return 1.0 - gamma * u


@njit(cache=True)
def inv_allow_side(side_is_long: bool, q: float, skip_q: float) -> bool:
    thr = abs(skip_q)
    if thr <= 0.0:
        return True
    if side_is_long and q >= thr:
        return False
    if (not side_is_long) and q <= -thr:
        return False
    return True


@njit(cache=True)
def inv_room_clips(side_is_long: bool, q: float, q_max: float) -> float:
    if side_is_long:
        room = q_max - q
    else:
        room = q_max + q
    if room < 0.0:
        return 0.0
    return room


@njit(cache=True)
def inv_skew_limit(
    side_is_long: bool,
    ref: float,
    mid: float,
    depth: float,
    depth_mult: float,
    min_depth: float,
    max_depth: float,
) -> tuple[float, float]:
    """Recompute limit from skewed depth; keep post-only-safe vs mid when possible."""
    if ref <= 0.0 or not np.isfinite(ref):
        return np.nan, depth
    d = depth * depth_mult
    if d < min_depth:
        d = min_depth
    if d > max_depth:
        d = max_depth
    if d < 0.0:
        d = 0.0
    if side_is_long:
        lim = ref * (1.0 - d)
        # Stay strictly below mid when possible (maker).
        if np.isfinite(mid) and mid > 0.0 and lim >= mid:
            lim = mid * (1.0 - 1e-6)
            if ref > 0.0:
                d = (ref - lim) / ref
        return lim, d
    lim = ref * (1.0 + d)
    if np.isfinite(mid) and mid > 0.0 and lim <= mid:
        lim = mid * (1.0 + 1e-6)
        if ref > 0.0:
            d = (lim - ref) / ref
    return lim, d


@njit(cache=True)
def inv_q_from_lots(
    sides_long: np.ndarray,
    notionals: np.ndarray,
    clip_usd: float,
) -> float:
    """Signed inventory in clip units from parallel side/notional arrays."""
    if clip_usd <= 0.0:
        return 0.0
    q = 0.0
    n = notionals.shape[0]
    for i in range(n):
        ntl = notionals[i]
        if ntl <= 0.0:
            continue
        if sides_long[i]:
            q += ntl / clip_usd
        else:
            q -= ntl / clip_usd
    return q


def size_curve(
    q: np.ndarray,
    *,
    kappa: float,
    size_floor: float = 0.05,
    size_cap: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical bid/ask size multipliers vs q (for plots)."""
    qq = np.asarray(q, dtype=np.float64)
    bid = np.empty_like(qq)
    ask = np.empty_like(qq)
    for i in range(qq.shape[0]):
        bid[i] = inv_size_mult(True, float(qq[i]), float(kappa), float(size_floor), float(size_cap))
        ask[i] = inv_size_mult(False, float(qq[i]), float(kappa), float(size_floor), float(size_cap))
    return bid, ask


__all__ = [
    "InventoryPolicy",
    "inv_allow_side",
    "inv_depth_mult",
    "inv_q_from_lots",
    "inv_room_clips",
    "inv_size_mult",
    "inv_skew_limit",
    "size_curve",
]
