"""Light Avellaneda–Stoikov-style quote helpers for Kraken MM.

Width: ``half = max(fee_floor, book_half + join_buffer[, intensity])``.
Intensity (when enabled): ``(1/γ)·ln(1 + γ/κ)`` in **bps**, with κ calibrated
**per bp** (fitted median ≈ 0.17). ``AsParams.kappa=50`` was a dead default —
the intensity term was never applied to width.

Center: inventory/portfolio reservation (capacity-normalized skew), optionally
blended with a short-horizon AS reservation term when sigma is set.

Kept local to kraken_mm (no deribit_mm import) so the LIVE path stays
self-contained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BP = 1e-4
SECONDS_IN_YEAR = 365 * 24 * 3600

# Fitted median κ from fill_rate_vs_depth_kappa (fills/sec vs depth-bps).
FITTED_KAPPA_PER_BP = 0.17


@dataclass(frozen=True)
class AsParams:
    gamma: float = 0.1
    # κ per bp of depth (not Deribit's fractional-price κ≈5000).
    kappa: float = FITTED_KAPPA_PER_BP
    horizon_s: float = 3600.0
    q_cap: float = 2.0
    max_shift_bps: float = 25.0
    sigma: float = 0.4

    def horizon_years(self) -> float:
        hs = max(0.0, float(self.horizon_s))
        return hs / float(SECONDS_IN_YEAR) if hs > 0.0 else 0.0


def fee_floor_bps(maker_fee_bps: float, fee_buffer_bps: float) -> float:
    return max(0.0, float(maker_fee_bps)) + max(0.0, float(fee_buffer_bps))


def intensity_half_spread_bps(*, kappa: float, gamma: float) -> float:
    """AS intensity half-spread in **bps** when ``kappa`` is per-bp.

    ``δ = (1/γ)·ln(1 + γ/κ)``. Limits: γ→0 → 1/κ; κ≤0 → 0 (caller disables).
    """
    k = float(kappa)
    g = float(gamma)
    if not math.isfinite(k) or k <= 0.0:
        return 0.0
    if not math.isfinite(g) or g <= 0.0:
        return 1.0 / k
    out = (1.0 / g) * math.log1p(g / k)
    return out if math.isfinite(out) else 0.0


def join_half_spread_bps(
    *,
    fee_floor: float,
    book_spread_bps: float,
    join_buffer_bps: float,
    kappa: float = 0.0,
    gamma: float = 0.1,
    use_kappa_width: bool = False,
) -> float:
    """half = max(fee_floor, book½ + join_buffer[, intensity(κ)]).

    Intensity is opted in via ``use_kappa_width`` (env
    ``KRAKEN_MM_AS_KAPPA_WIDTH``). κ is per bp; set width kill-switch off or
    κ≤0 to keep the legacy fee/book floor only.
    """
    floor = max(0.0, float(fee_floor))
    book = max(0.0, float(book_spread_bps))
    buf = max(0.0, float(join_buffer_bps))
    if book <= 0.0:
        half = floor
    else:
        half = max(floor, 0.5 * book + buf)
    if use_kappa_width:
        half = max(
            half,
            intensity_half_spread_bps(kappa=float(kappa), gamma=float(gamma)),
        )
    return half


def combined_inventory_q(
    local_coin: float,
    net_delta_coin: float,
    *,
    equity_coin: float,
    soft_coin: float,
    max_position_coin: float,
) -> float:
    """Capacity-normalized inventory for reservation."""
    eq = float(equity_coin)
    soft = float(soft_coin) if float(soft_coin) > 0.0 else eq
    cap = float(max_position_coin)
    q = 0.0
    local_scale = eq if eq > 0.0 else cap
    if local_scale > 0.0:
        q += float(local_coin) / local_scale
    if soft > 0.0:
        q += float(net_delta_coin) / soft
    elif cap > 0.0:
        q += float(net_delta_coin) / cap
    return q


def linear_skew_bps(
    *,
    local_coin: float,
    net_delta_coin: float,
    max_position_coin: float,
    soft_coin: float,
    inventory_skew_bps: float,
    portfolio_skew_bps: float,
) -> float:
    """Deribit-legacy linear inv/port skew in bps (positive → push fair down)."""
    skew = 0.0
    mp = float(max_position_coin)
    if mp > 0.0:
        skew += float(inventory_skew_bps) * (float(local_coin) / mp)
    soft = float(soft_coin)
    if soft > 0.0:
        skew += float(portfolio_skew_bps) * (float(net_delta_coin) / soft)
    return float(skew)


def reservation_price(
    mid: float,
    q: float,
    *,
    sigma: float,
    params: AsParams,
) -> float:
    """AS reservation: r = mid · (1 - q·γ·σ²·T) with q / shift caps."""
    m = float(mid)
    if not math.isfinite(m) or m <= 0.0:
        return m
    cap = abs(float(params.q_cap))
    qc = float(q) if cap <= 0.0 else max(-cap, min(cap, float(q)))
    sig = max(0.0, float(sigma if sigma is not None else params.sigma))
    t = params.horizon_years()
    gamma = max(0.0, float(params.gamma))
    offset_frac = qc * gamma * (sig * sig) * t
    if not math.isfinite(offset_frac):
        offset_frac = 0.0
    max_shift = max(0.0, float(params.max_shift_bps)) * BP
    if max_shift > 0.0:
        offset_frac = max(-max_shift, min(max_shift, offset_frac))
    r = m * (1.0 - offset_frac)
    return r if math.isfinite(r) else m


def light_reservation(
    mid: float,
    *,
    local_coin: float,
    net_delta_coin: float,
    equity_coin: float,
    soft_coin: float,
    max_position_coin: float,
    inventory_skew_bps: float,
    portfolio_skew_bps: float,
    params: AsParams | None = None,
    use_as_term: bool = True,
) -> tuple[float, float]:
    """Return (reservation, skew_bps) for join_as quoting."""
    m = float(mid)
    if not math.isfinite(m) or m <= 0.0:
        return m, 0.0
    p = params or AsParams()
    lin = linear_skew_bps(
        local_coin=local_coin,
        net_delta_coin=net_delta_coin,
        max_position_coin=max_position_coin,
        soft_coin=soft_coin,
        inventory_skew_bps=inventory_skew_bps,
        portfolio_skew_bps=portfolio_skew_bps,
    )
    max_shift = max(0.0, float(p.max_shift_bps))
    if max_shift > 0.0:
        lin = max(-max_shift, min(max_shift, lin))
    r = m * (1.0 - lin * BP)
    if use_as_term:
        q = combined_inventory_q(
            local_coin,
            net_delta_coin,
            equity_coin=equity_coin,
            soft_coin=soft_coin,
            max_position_coin=max_position_coin,
        )
        r_as = reservation_price(m, q, sigma=p.sigma, params=p)
        r = 0.85 * r + 0.15 * r_as
    skew_bps = (m - r) / m / BP if m > 0 else 0.0
    return r, float(skew_bps)
