"""Minimal join_as / inventory skew helpers for HYPE paper MM."""

from __future__ import annotations

import math
from dataclasses import dataclass

BP = 1e-4

from hype_mm.gueant import gueant_half_and_inv_skew_bps


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    mid: float
    half_bps: float
    skew_bps: float
    reason: str
    fair_mid: float | None = None
    basis_skew_bps: float = 0.0


def fee_floor_bps(maker_fee_bps: float, fee_buffer_bps: float) -> float:
    return max(0.0, float(maker_fee_bps)) + max(0.0, float(fee_buffer_bps))


def intensity_half_spread_bps(*, kappa: float, gamma: float) -> float:
    """AS intensity half-spread in bps when kappa is per-bp."""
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
    floor = max(0.0, float(fee_floor))
    book = max(0.0, float(book_spread_bps))
    buf = max(0.0, float(join_buffer_bps))
    if book <= 0.0:
        half = floor
    else:
        half = max(floor, 0.5 * book + buf)
    if use_kappa_width:
        half = max(half, intensity_half_spread_bps(kappa=float(kappa), gamma=float(gamma)))
    return half


def inventory_skew_bps(
    *,
    position_coin: float,
    max_position_coin: float,
    skew_bps: float,
    soft_frac: float = 1.0,
    funding: float | None = None,
    funding_tilt_bps: float = 0.0,
    ofi_imb: float = 0.0,
    ofi_skew_bps: float = 0.0,
    use_as_reservation: bool = False,
    as_sigma: float = 0.8,
    as_horizon_s: float = 3600.0,
    as_reservation_weight: float = 0.35,
    gamma: float = 0.1,
    gueant_inv_skew: float | None = None,
) -> float:
    soft = max(1e-12, float(soft_frac) * float(max_position_coin))
    q = float(position_coin) / soft
    q = max(-1.0, min(1.0, q))
    skew = -q * float(skew_bps)
    if gueant_inv_skew is not None and math.isfinite(float(gueant_inv_skew)):
        skew = 0.5 * skew + 0.5 * float(gueant_inv_skew)
    if use_as_reservation and as_sigma > 0 and as_horizon_s > 0:
        t_years = float(as_horizon_s) / (365.0 * 24.0 * 3600.0)
        as_skew = q * float(gamma) * (float(as_sigma) ** 2) * t_years / BP
        as_skew = max(-25.0, min(25.0, as_skew))
        w = max(0.0, min(1.0, float(as_reservation_weight)))
        skew = (1.0 - w) * skew + w * (-as_skew)
    if ofi_skew_bps > 0 and math.isfinite(ofi_imb):
        imb = max(-1.0, min(1.0, float(ofi_imb)))
        skew += -imb * float(ofi_skew_bps)
    if funding_tilt_bps > 0 and funding is not None and math.isfinite(float(funding)):
        # Inventory-only tilt (not a funding farm): positive funding → prefer short.
        skew += math.tanh(float(funding) / 1e-4) * float(funding_tilt_bps)
    return float(skew)


def make_join_as_quote(
    *,
    bid: float,
    ask: float,
    position_coin: float,
    max_position_coin: float,
    maker_fee_bps: float,
    fee_buffer_bps: float,
    join_buffer_bps: float,
    inventory_skew_bps_max: float,
    soft_frac: float = 1.0,
    kappa: float = 0.0,
    gamma: float = 0.1,
    use_kappa_width: bool = False,
    funding: float | None = None,
    funding_tilt_bps: float = 0.0,
    fair_mid: float | None = None,
    basis_skew_bps: float = 0.0,
    toxicity_widen_bps: float = 0.0,
    ofi_imb: float = 0.0,
    ofi_skew_bps: float = 0.0,
    use_as_reservation: bool = False,
    as_sigma: float = 0.8,
    as_horizon_s: float = 3600.0,
    as_reservation_weight: float = 0.35,
    use_gueant: bool = False,
    gueant_A: float = 1.0,
    bid_sz: float | None = None,
    ask_sz: float | None = None,
) -> Quote | None:
    if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > bid):
        return None
    mid = 0.5 * (bid + ask)
    book_spread_bps = (ask - bid) / mid / BP
    half = join_half_spread_bps(
        fee_floor=fee_floor_bps(maker_fee_bps, fee_buffer_bps),
        book_spread_bps=book_spread_bps,
        join_buffer_bps=join_buffer_bps,
        kappa=kappa,
        gamma=gamma,
        use_kappa_width=use_kappa_width,
    )
    gueant_inv = None
    if use_gueant and kappa > 0:
        soft = max(1e-12, float(soft_frac) * float(max_position_coin))
        qn = max(-1.0, min(1.0, float(position_coin) / soft))
        g_half, gueant_inv = gueant_half_and_inv_skew_bps(
            q_norm=qn, kappa=kappa, gamma=gamma, sigma=as_sigma, A=gueant_A
        )
        half = max(half, g_half)
    if toxicity_widen_bps > 0:
        half = half + float(toxicity_widen_bps)
    imb = ofi_imb
    if (bid_sz is not None) and (ask_sz is not None):
        bs, az = float(bid_sz), float(ask_sz)
        d = bs + az
        if d > 0:
            imb = (bs - az) / d
    skew = inventory_skew_bps(
        position_coin=position_coin,
        max_position_coin=max_position_coin,
        skew_bps=inventory_skew_bps_max,
        soft_frac=soft_frac,
        funding=funding,
        funding_tilt_bps=funding_tilt_bps,
        ofi_imb=imb,
        ofi_skew_bps=ofi_skew_bps,
        use_as_reservation=use_as_reservation,
        as_sigma=as_sigma,
        as_horizon_s=as_horizon_s,
        as_reservation_weight=as_reservation_weight,
        gamma=gamma,
        gueant_inv_skew=gueant_inv,
    )
    # Reservation: optional cross-venue fair (basis-clipped) + local inventory skew.
    reserve = mid
    basis = float(basis_skew_bps)
    if fair_mid is not None and float(fair_mid) > 0.0 and math.isfinite(float(fair_mid)):
        reserve = float(fair_mid)
    elif abs(basis) > 0.0 and math.isfinite(basis):
        reserve = mid * (1.0 + basis * BP)
    center = reserve * (1.0 + skew * BP)
    q_bid = center * (1.0 - half * BP)
    q_ask = center * (1.0 + half * BP)
    q_bid = min(q_bid, bid)
    q_ask = max(q_ask, ask)
    reason = "as_skew" if abs(skew) >= 0.25 else "as_join"
    if abs(basis) >= 0.25 or (
        fair_mid is not None and abs(float(fair_mid) - mid) / mid / BP >= 0.25
    ):
        reason = reason + "+fair"
    return Quote(
        bid=q_bid,
        ask=q_ask,
        mid=mid,
        half_bps=half,
        skew_bps=skew,
        reason=reason,
        fair_mid=float(fair_mid) if fair_mid is not None else None,
        basis_skew_bps=basis,
    )
