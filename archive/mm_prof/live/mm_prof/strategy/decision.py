"""Compose FV / skew / spread / inventory into a quote decision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fair_value import FairValueResult, compute_fair_value
from .inventory import apply_kill_latch, inventory_zones
from .params import SPEC_VERSION, StrategyParams
from .skew import compute_skew
from .spread import NODE_MID, compute_spread, compute_spread_mult


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    spec_version: str
    fv: float
    fv_confidence: float
    skew: float
    spread: float
    bid: float
    ask: float
    skew_mult: float
    skew_side: int
    spread_mult: float
    inventory_pace_mult: float
    cross_unwind: float
    signal_ids: tuple[str, ...]
    kill_latched: bool


def build_quote_decision(
    *,
    mid: float,
    inventory: float,
    vwap_hot: float = float("nan"),
    vwap_session: float = float("nan"),
    vwap_std: float = float("nan"),
    poc: float = float("nan"),
    vah: float = float("nan"),
    val: float = float("nan"),
    h1b1_stability: float = 1.0,
    zone_mid: float = float("nan"),
    h11_fade_sign: float = 0.0,
    h11_strength: float = 1.0,
    h8_fade_sign: float = 0.0,
    h8_strength: float = 1.0,
    depth_imbalance: float = 0.0,
    node_regime: int = NODE_MID,
    kill_latched: bool = False,
    params: StrategyParams | None = None,
) -> QuoteDecision:
    """Pure quote decision matching STRATEGY_SPEC.md; no engine I/O."""
    p = params or StrategyParams()
    if p.spec_version != SPEC_VERSION:
        raise ValueError(
            f"params.spec_version={p.spec_version!r} != pinned SPEC_VERSION={SPEC_VERSION!r}"
        )

    fv_res: FairValueResult = compute_fair_value(
        vwap_hot=vwap_hot,
        vwap_session=vwap_session,
        poc=poc,
        mid=mid,
        h1b1_stability=h1b1_stability,
        params=p,
    )
    inv = inventory_zones(inventory, p)

    skew_res = compute_skew(
        inventory=inventory,
        mid=mid,
        vwap_ref=fv_res.vwap_ref if np.isfinite(fv_res.vwap_ref) else vwap_session,
        vwap_std=vwap_std,
        zone_mid=zone_mid,
        h11_fade_sign=h11_fade_sign,
        h11_strength=h11_strength,
        h8_fade_sign=h8_fade_sign,
        h8_strength=h8_strength,
        depth_imbalance=depth_imbalance,
        soft_boost_active=inv.in_soft,
        params=p,
    )

    spr = compute_spread_mult(
        node_regime=node_regime,
        vah=vah,
        val=val,
        poc=poc,
        depth_imbalance=depth_imbalance,
        fv_confidence=fv_res.fv_confidence,
        params=p,
    )

    skew = skew_res.skew
    skew_side = skew_res.skew_side
    skew_mult = skew_res.skew_mult
    spread_mult = spr.spread_mult
    pace = inv.inventory_pace_mult
    cross = inv.cross_unwind

    if kill_latched:
        skew, spread_mult, pace = apply_kill_latch(
            skew=skew,
            spread_mult=spread_mult,
            inventory_pace_mult=pace,
            params=p,
        )
        skew_side = 0
        skew_mult = 1.0
        # Prefer flatten: cross remaining inventory fully when latched
        if abs(inventory) > 1e-15:
            cross = -float(inventory)

    # Hard zone: zero inventory-increasing lean already via κ_inv; drop passive
    # inventory-driven lean direction conflicting with flatten is handled by κ_inv sign.
    if inv.in_hard and not kill_latched:
        # Stop adding inventory via skew: if long, force non-positive skew; if short, non-negative
        if inventory > 0.0 and skew > 0.0:
            skew = 0.0
            skew_side = 0
            skew_mult = 1.0
        elif inventory < 0.0 and skew < 0.0:
            skew = 0.0
            skew_side = 0
            skew_mult = 1.0

    spread = compute_spread(mid, spread_mult, p)
    half = 0.5 * spread if np.isfinite(spread) else float("nan")
    fv = fv_res.fv
    if np.isfinite(fv) and np.isfinite(half) and np.isfinite(mid):
        bid = fv - half + skew * mid
        ask = fv + half + skew * mid
    else:
        bid = float("nan")
        ask = float("nan")

    # Contributors: survivors that were active and moved a lever
    contrib: list[str] = []
    active = p.active_ids()
    for sid, val in skew_res.components.items():
        if sid == "inventory":
            continue
        if sid in active and abs(val) > 0.0:
            contrib.append(sid)
    for sid, mult in spr.factors.items():
        if sid in active and abs(mult - 1.0) > 1e-15 and sid not in contrib:
            contrib.append(sid)
    if "H1B.1" in active and fv_res.fv_confidence > 0.0 and "H1B.1" not in contrib:
        contrib.append("H1B.1")

    return QuoteDecision(
        spec_version=SPEC_VERSION,
        fv=float(fv) if np.isfinite(fv) else float("nan"),
        fv_confidence=float(fv_res.fv_confidence),
        skew=float(skew),
        spread=float(spread) if np.isfinite(spread) else float("nan"),
        bid=float(bid),
        ask=float(ask),
        skew_mult=float(skew_mult),
        skew_side=int(skew_side),
        spread_mult=float(spread_mult),
        inventory_pace_mult=float(pace),
        cross_unwind=float(cross),
        signal_ids=tuple(contrib),
        kill_latched=bool(kill_latched),
    )


__all__ = ["QuoteDecision", "build_quote_decision"]
