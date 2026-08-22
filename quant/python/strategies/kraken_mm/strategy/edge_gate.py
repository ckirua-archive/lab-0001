"""Maker edge gate: join / behind / skip from fair - fee - E[MO].

Research-first helper. LIVE path stays on blunt fee floor + antifarm until a
bakeoff PASSes (see ``research/MODEL_QUOTING_VS_BLUNT_GATES.md``).

edge_hat(s, p) =
    sign(s) * (fair - p) / mid * 1e4
  - maker_fee_bps
  - E[adverse markout bps | x]

Positive edge_hat => quote is maker-edge positive after fee and expected tox.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


BPS = 1e-4


class QuoteAction(str, Enum):
    JOIN = "join"
    BEHIND = "behind"
    SKIP = "skip"


@dataclass(frozen=True)
class EdgeGateConfig:
    maker_fee_bps: float = 2.0
    # Constant E[MO] in adverse bps (positive = expected markout loss).
    # v0: fill-conditional empirical |adverse| from blunt tape; not OF/tox.
    e_mo_bps: float = 0.0
    theta_join: float = 0.0
    theta_behind: float = -2.0
    # Extra half-ticks / half-bps when stepping behind (price units via mid).
    behind_bps: float = 1.0
    tick: float = 1.0


@dataclass(frozen=True)
class EdgeDecision:
    action: QuoteAction
    edge_hat_bps: float
    micro_edge_bps: float
    fee_bps: float
    e_mo_bps: float
    price: float | None


def micro_edge_bps(*, side: str, fair: float, price: float, mid: float) -> float:
    """Maker micro-edge in bps: buy wants fair > px; sell wants px > fair."""
    m = float(mid) if float(mid) > 0 else float(fair)
    if m <= 0 or float(price) <= 0:
        return 0.0
    s = str(side).lower()
    if s in ("buy", "bid", "b"):
        return (float(fair) - float(price)) / m / BPS
    if s in ("sell", "ask", "s"):
        return (float(price) - float(fair)) / m / BPS
    return 0.0


def edge_hat_bps(
    *,
    side: str,
    fair: float,
    price: float,
    mid: float,
    maker_fee_bps: float,
    e_mo_bps: float,
) -> tuple[float, float]:
    """Return (edge_hat_bps, micro_edge_bps)."""
    micro = micro_edge_bps(side=side, fair=fair, price=price, mid=mid)
    hat = micro - max(0.0, float(maker_fee_bps)) - max(0.0, float(e_mo_bps))
    return hat, micro


def _tick_floor(px: float, tick: float) -> float:
    t = float(tick)
    if t <= 0:
        return float(px)
    return (float(px) // t) * t


def _tick_ceil(px: float, tick: float) -> float:
    t = float(tick)
    if t <= 0:
        return float(px)
    return math.ceil(float(px) / t - 1e-15) * t


def step_behind_price(
    *,
    side: str,
    join_px: float,
    mid: float,
    tick: float,
    behind_bps: float,
) -> float:
    """One step outside join (max(tick, behind_bps))."""
    m = float(mid) if float(mid) > 0 else float(join_px)
    step = max(float(tick), m * max(0.0, float(behind_bps)) * BPS)
    s = str(side).lower()
    if s in ("buy", "bid", "b"):
        return _tick_floor(float(join_px) - step, tick)
    return _tick_ceil(float(join_px) + step, tick)


def decide_quote(
    *,
    side: str,
    fair: float,
    join_px: float,
    mid: float,
    cfg: EdgeGateConfig,
    e_mo_bps: float | None = None,
) -> EdgeDecision:
    """Map edge_hat at join_px -> join / behind / skip (+ optional behind px).

    ``e_mo_bps`` overrides ``cfg.e_mo_bps`` when set (conditional E[MO|x]).
    """
    emo = max(0.0, float(cfg.e_mo_bps if e_mo_bps is None else e_mo_bps))
    hat, micro = edge_hat_bps(
        side=side,
        fair=fair,
        price=join_px,
        mid=mid,
        maker_fee_bps=cfg.maker_fee_bps,
        e_mo_bps=emo,
    )
    fee = max(0.0, float(cfg.maker_fee_bps))
    if hat >= float(cfg.theta_join):
        return EdgeDecision(
            action=QuoteAction.JOIN,
            edge_hat_bps=hat,
            micro_edge_bps=micro,
            fee_bps=fee,
            e_mo_bps=emo,
            price=float(join_px),
        )
    if hat >= float(cfg.theta_behind):
        behind_px = step_behind_price(
            side=side,
            join_px=join_px,
            mid=mid,
            tick=cfg.tick,
            behind_bps=cfg.behind_bps,
        )
        return EdgeDecision(
            action=QuoteAction.BEHIND,
            edge_hat_bps=hat,
            micro_edge_bps=micro,
            fee_bps=fee,
            e_mo_bps=emo,
            price=behind_px,
        )
    return EdgeDecision(
        action=QuoteAction.SKIP,
        edge_hat_bps=hat,
        micro_edge_bps=micro,
        fee_bps=fee,
        e_mo_bps=emo,
        price=None,
    )


def postfill_rejoin_ok(
    *,
    side: str,
    fair: float,
    price: float,
    mid: float,
    maker_fee_bps: float,
    e_mo_bps: float,
    theta_rejoin: float,
) -> bool:
    """Opposite-side rejoin after a fill: require edge_hat >= theta_rejoin."""
    hat, _ = edge_hat_bps(
        side=side,
        fair=fair,
        price=price,
        mid=mid,
        maker_fee_bps=maker_fee_bps,
        e_mo_bps=e_mo_bps,
    )
    return hat >= float(theta_rejoin)


__all__ = [
    "BPS",
    "QuoteAction",
    "EdgeGateConfig",
    "EdgeDecision",
    "micro_edge_bps",
    "edge_hat_bps",
    "step_behind_price",
    "decide_quote",
    "postfill_rejoin_ok",
]
