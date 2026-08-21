"""Avellaneda–Stoikov reservation price + optimal half-spread (pure math).

Wave-1 Agent I deliverable. Engine wiring is Wave-2; this module stays
side-effect free aside from optional ``DERIBIT_MM_AS_*`` env defaults.

Formulas (relative vol σ, inventory q in capacity units)::

    r = mid - q · γ · σ² · T · mid
    δ = γ·σ²·T / 2 + (1/γ) · ln(1 + γ/κ)   # fractional; returned in bps

Fee floor is never undercut. See research stub below for promote-path notes.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

BP = 1e-4
SECONDS_IN_YEAR = 365 * 24 * 3600

# Defaults tuned for relative EWMA vol (~40%) and micro-equity capacity q.
DEFAULT_GAMMA = 0.1
DEFAULT_KAPPA = 1.5
DEFAULT_HORIZON_S = 3600.0  # 1h AS horizon when T omitted by caller convention
DEFAULT_Q_CAP = 2.0
DEFAULT_MAX_SHIFT_BPS = 50.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class ReservationParams:
    """AS risk-aversion / intensity knobs + inventory / shift caps.

    Attributes:
        gamma: risk aversion (γ > 0)
        kappa: order-arrival intensity (κ > 0)
        horizon_s: default time horizon in seconds (caller may pass T in years)
        q_cap: clamp ``|q|`` before reservation
        max_shift_bps: clamp ``|r - mid| / mid`` in bps
    """

    gamma: float = DEFAULT_GAMMA
    kappa: float = DEFAULT_KAPPA
    horizon_s: float = DEFAULT_HORIZON_S
    q_cap: float = DEFAULT_Q_CAP
    max_shift_bps: float = DEFAULT_MAX_SHIFT_BPS

    @classmethod
    def from_env(cls) -> ReservationParams:
        """Load from ``DERIBIT_MM_AS_*`` (invalid / empty → defaults)."""
        return cls(
            gamma=_env_float("DERIBIT_MM_AS_GAMMA", DEFAULT_GAMMA),
            kappa=_env_float("DERIBIT_MM_AS_KAPPA", DEFAULT_KAPPA),
            horizon_s=_env_float("DERIBIT_MM_AS_HORIZON_S", DEFAULT_HORIZON_S),
            q_cap=_env_float("DERIBIT_MM_AS_Q_CAP", DEFAULT_Q_CAP),
            max_shift_bps=_env_float(
                "DERIBIT_MM_AS_MAX_SHIFT_BPS", DEFAULT_MAX_SHIFT_BPS
            ),
        )

    def horizon_years(self) -> float:
        """``horizon_s`` expressed in years (AS time unit)."""
        hs = max(0.0, float(self.horizon_s))
        return hs / float(SECONDS_IN_YEAR) if hs > 0.0 else 0.0


def combined_inventory_q(
    local_btc: float,
    net_delta_btc: float,
    equity_btc: float,
    soft_btc: float,
) -> float:
    """Combine local position + portfolio net into AS inventory units.

    ``q = local / equity + net / soft`` with soft falling back to equity when
    ``soft_btc <= 0``. Missing / non-positive scales contribute 0 (not inf).
    """
    eq = float(equity_btc)
    soft = float(soft_btc) if float(soft_btc) > 0.0 else eq
    q = 0.0
    if eq > 0.0:
        q += float(local_btc) / eq
    if soft > 0.0:
        q += float(net_delta_btc) / soft
    return q


def _clamp_q(q: float, params: ReservationParams) -> float:
    cap = abs(float(params.q_cap))
    if cap <= 0.0:
        return float(q)
    return max(-cap, min(cap, float(q)))


def _as_intensity_half(params: ReservationParams) -> float:
    """Fractional half-spread intensity term ``(1/γ) ln(1 + γ/κ)``.

    Limits: γ→0 → 1/κ; κ→0 with γ>0 → +inf (caller still floors on fee).
    """
    gamma = float(params.gamma)
    kappa = float(params.kappa)
    if kappa <= 0.0:
        return math.inf if gamma > 0.0 else 0.0
    if gamma <= 0.0:
        return 1.0 / kappa
    return (1.0 / gamma) * math.log(1.0 + gamma / kappa)


def reservation_price(
    mid: float,
    q: float,
    sigma: float,
    T: float,
    params: ReservationParams,
) -> float:
    """AS reservation price: ``r = mid - q·γ·σ²·T·mid`` (relative vol).

    Long inventory (q > 0) → r < mid. ``|q|`` and ``|r-mid|/mid`` are capped.
    Finite at σ=0 or T=0 (returns mid after caps).
    """
    m = float(mid)
    if not math.isfinite(m) or m <= 0.0:
        return m
    qc = _clamp_q(q, params)
    sig = float(sigma)
    t = max(0.0, float(T))
    # Relative-vol form of plan: r = mid - q·γ·σ²·T  (offset scaled by mid).
    gamma = max(0.0, float(params.gamma))
    offset_frac = qc * gamma * (sig * sig) * t
    if not math.isfinite(offset_frac):
        offset_frac = 0.0
    max_shift = max(0.0, float(params.max_shift_bps)) * BP
    if max_shift > 0.0:
        offset_frac = max(-max_shift, min(max_shift, offset_frac))
    r = m * (1.0 - offset_frac)
    if not math.isfinite(r):
        return m
    return r


def join_half_spread_bps(
    fee_floor_bps: float,
    book_spread_bps: float,
    join_buffer_bps: float,
) -> float:
    """Join-as base half: ``max(fee_floor, book½ + join_buffer)`` in bps.

    Used by ``QUOTE_MODEL=join_as`` so width is book/fee-driven, not
    ``optimal_half_spread`` (γ·σ²·T). AS reservation still owns inventory skew.
    """
    floor = max(0.0, float(fee_floor_bps))
    book = max(0.0, float(book_spread_bps))
    buf = max(0.0, float(join_buffer_bps))
    if book <= 0.0:
        return floor
    return max(floor, 0.5 * book + buf)


def optimal_half_spread(
    sigma: float,
    T: float,
    fee_floor_bps: float,
    params: ReservationParams,
) -> float:
    """AS optimal half-spread in **bps**, never below ``fee_floor_bps``.

    ``δ_frac = γ·σ²·T/2 + (1/γ)·ln(1+γ/κ)``; returned as ``δ_frac / BP``.
    Finite when σ=0 (intensity term + fee floor).

    Note: this floors δ vs **reservation**. After skew, distance from **mid**
    on the aggressive side can still undercut the fee floor — use
    ``as_halves_fee_floor_clamp`` before building the ladder.
    """
    floor = max(0.0, float(fee_floor_bps))
    sig = float(sigma)
    t = max(0.0, float(T))
    gamma = max(0.0, float(params.gamma))
    vol_term = 0.5 * gamma * (sig * sig) * t
    intensity = _as_intensity_half(params)
    as_frac = vol_term + intensity
    if not math.isfinite(as_frac):
        return floor if math.isfinite(floor) else 0.0
    as_bps = as_frac / BP
    return max(floor, as_bps)


def as_halves_fee_floor_clamp(
    mid: float,
    reservation: float,
    half_abs: float,
    fee_floor_bps: float,
) -> tuple[float, float]:
    """Hard-clamp AS halves so each side stays ≥ fee floor **vs mid**.

    AS places at ``r ∓ δ``. Inventory / MO-alpha skew moves ``r`` off mid, so
    the aggressive side's mid-distance can fall below ``fee_floor_bps`` even
    when ``δ`` itself was floored. This returns ``(bid_half, ask_half)`` in
    absolute price units for ``build_ladder`` (still ``r ∓ half``), widening
    only the side that would punch through the floor. Skew stays asymmetric.

    Floor is the existing maker+buffer (or mkt_impact) value in bps — not a
    new fee. Above-floor sides are unchanged.
    """
    m = float(mid)
    r = float(reservation)
    delta = max(0.0, float(half_abs))
    if not math.isfinite(m) or m <= 0.0 or not math.isfinite(r):
        return delta, delta
    floor_bps = max(0.0, float(fee_floor_bps))
    if not math.isfinite(floor_bps) or floor_bps <= 0.0:
        return delta, delta
    floor_abs = m * floor_bps * BP
    if not math.isfinite(floor_abs) or floor_abs <= 0.0:
        return delta, delta

    bid = r - delta
    ask = r + delta
    # Never closer to mid than the fee floor (aggressive side widens).
    bid = min(bid, m - floor_abs)
    ask = max(ask, m + floor_abs)

    half_bid = r - bid
    half_ask = ask - r
    if not math.isfinite(half_bid) or half_bid < 0.0:
        half_bid = delta
    if not math.isfinite(half_ask) or half_ask < 0.0:
        half_ask = delta
    return half_bid, half_ask


def optimal_half_spread_widened(
    sigma: float,
    T: float,
    fee_floor_bps: float,
    params: ReservationParams,
    *,
    widen_bps: float = 0.0,
) -> float:
    """``optimal_half_spread`` plus optional short-horizon RV widen (bps).

    Fee floor still applies to the AS core; ``widen_bps`` is additive on top
    (same composition as toxicity widen / strategy_selector ``vol_widen_bps``).
    See ``deribit_mm.strategy.vol_widen`` + ``research/RV_WIDEN_AS.md``.
    """
    base = optimal_half_spread(sigma, T, fee_floor_bps, params)
    add = max(0.0, float(widen_bps))
    if not math.isfinite(add) or add <= 0.0:
        return base
    out = float(base) + add
    return out if math.isfinite(out) else base


def bump_sigma_for_risk_z(
    sigma: float,
    risk_z: float,
    *,
    scale: float = 0.10,
    z_cap: float = 4.0,
) -> float:
    """Scale AS σ by ``1 + scale · min(max(risk_z, 0), z_cap)`` (RV risk bump)."""
    s = float(sigma)
    if not math.isfinite(s) or s < 0.0:
        s = 0.0
    z = max(0.0, float(risk_z))
    cap = max(0.0, float(z_cap))
    if cap > 0.0:
        z = min(z, cap)
    m = 1.0 + max(0.0, float(scale)) * z
    if not math.isfinite(m) or m <= 0.0:
        return s
    return s * m


# ---------------------------------------------------------------------------
# Research stub (promote-path notes for AS_MULTILEVEL_SIM.md)
# ---------------------------------------------------------------------------
#
# Hypotheses to falsify in sim:
# 1. AS reservation + fee-floor half-spread beats linear inv/port skew on
#    markout-adjusted maker PnL at layers ∈ {1,3,5} and equity 0.01–0.1 BTC.
# 2. Soft/hard portfolio bands still gate risk; AS q only moves the mid — it
#    must not increase hard-fuse hit rate vs legacy on holdout tape.
# 3. γ/κ grid: start at defaults; raise γ if inventory dwell is too long, raise
#    κ (or fee floor) if spreads are too tight vs adverse selection.
# Promote only after written gate in research/AS_MULTILEVEL_SIM.md passes.
#
# Optional RV widen hook (default off — DERIBIT_MM_RV_WIDEN=0):
#   from deribit_mm.strategy.vol_widen import (
#       RvWidenTracker, apply_rv_widen_half_spread,
#       apply_rv_widen_size, apply_rv_widen_sigma,
#   )
#   d = tracker.evaluate(now=ts)
#   half = optimal_half_spread_widened(vol, T, floor, params, widen_bps=d.widen_half_spread_bps)
#   # or: half = apply_rv_widen_half_spread(optimal_half_spread(...), d)
#   qty *= d.size_mult;  vol = apply_rv_widen_sigma(vol, d)
#
