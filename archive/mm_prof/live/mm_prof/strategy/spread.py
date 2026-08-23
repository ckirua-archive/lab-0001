"""Spread width multipliers (STRATEGY_SPEC §3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import StrategyParams

# Node regime labels for H3
NODE_HVN: int = 1
NODE_LVN: int = -1
NODE_MID: int = 0


@dataclass(frozen=True, slots=True)
class SpreadResult:
    spread: float
    spread_mult: float
    factors: dict[str, float]


def factor_h3(node_regime: int, params: StrategyParams) -> float:
    if node_regime == NODE_HVN:
        return float(params.h3_hvn)
    if node_regime == NODE_LVN:
        return float(params.h3_lvn)
    return 1.0


def factor_h10(vah: float, val: float, poc: float, params: StrategyParams) -> float:
    if not (np.isfinite(vah) and np.isfinite(val) and np.isfinite(poc) and poc > 0.0 and vah >= val):
        return 1.0
    width = (vah - val) / poc
    m = 1.0 + params.h10_k * (width - params.h10_width_ref)
    return float(np.clip(m, params.h10_min, params.h10_max))


def factor_depth(depth_imbalance: float, params: StrategyParams) -> float:
    if not np.isfinite(depth_imbalance):
        return 1.0
    if abs(depth_imbalance) >= params.depth_extreme:
        return float(params.depth_widen)
    return 1.0


def factor_confidence(fv_confidence: float, params: StrategyParams) -> float:
    c = float(np.clip(fv_confidence, 0.0, 1.0)) if np.isfinite(fv_confidence) else 0.0
    m = 1.0 + params.conf_widen * (1.0 - c)
    return float(np.clip(m, 1.0, params.conf_widen_max))


def compute_spread_mult(
    *,
    node_regime: int = NODE_MID,
    vah: float = float("nan"),
    val: float = float("nan"),
    poc: float = float("nan"),
    depth_imbalance: float = 0.0,
    fv_confidence: float = 1.0,
    params: StrategyParams | None = None,
) -> SpreadResult:
    """``spread_mult = clip(m_h3 * m_h10 * m_depth * m_conf, ...)``; spread uses mid externally."""
    p = params or StrategyParams()
    active = p.active_ids()
    factors: dict[str, float] = {}

    m_h3 = factor_h3(node_regime, p) if "H3" in active else 1.0
    factors["H3"] = m_h3

    m_h10 = factor_h10(vah, val, poc, p) if "H10" in active else 1.0
    factors["H10"] = m_h10

    m_depth = factor_depth(depth_imbalance, p) if "DEPTH" in active else 1.0
    factors["DEPTH"] = m_depth

    # FV confidence always applies when H1B.1 active (or always as FV gate)
    m_conf = factor_confidence(fv_confidence, p) if "H1B.1" in active else 1.0
    factors["H1B.1"] = m_conf

    mult = float(
        np.clip(
            m_h3 * m_h10 * m_depth * m_conf,
            p.spread_mult_min,
            p.spread_mult_max,
        )
    )
    return SpreadResult(spread=float("nan"), spread_mult=mult, factors=factors)


def compute_spread(
    mid: float,
    spread_mult: float,
    params: StrategyParams | None = None,
) -> float:
    """Absolute price spread = ``s0 * spread_mult * mid``."""
    p = params or StrategyParams()
    if not np.isfinite(mid) or mid <= 0.0:
        return float("nan")
    return float(p.s0 * spread_mult * mid)


__all__ = [
    "NODE_HVN",
    "NODE_LVN",
    "NODE_MID",
    "SpreadResult",
    "compute_spread",
    "compute_spread_mult",
    "factor_confidence",
    "factor_depth",
    "factor_h3",
    "factor_h10",
]
