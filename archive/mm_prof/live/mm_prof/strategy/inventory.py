"""Inventory soft/hard zones, pace, and kill latch (STRATEGY_SPEC §4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import StrategyParams


@dataclass(frozen=True, slots=True)
class InventoryState:
    inventory_norm: float
    in_soft: bool
    in_hard: bool
    at_cap: bool
    inventory_pace_mult: float
    cross_unwind: float  # signed taker qty: +buy to cover short, -sell to cut long


def inventory_zones(
    inventory: float,
    params: StrategyParams | None = None,
) -> InventoryState:
    """Classify inventory vs soft / hard-cross / cap; compute pace and cross size."""
    p = params or StrategyParams()
    max_pos = p.max_pos if p.max_pos > 0.0 else 1.0
    inv = float(inventory)
    abs_inv = abs(inv)
    norm = inv / max_pos
    abs_norm = abs(norm)

    in_soft = abs_norm >= p.soft_inv and abs_norm < p.inv_cross
    in_hard = abs_norm >= p.inv_cross
    at_cap = abs_norm >= 1.0 - 1e-15

    # pace amplifies above soft threshold
    denom = max(1e-12, 1.0 - p.soft_inv)
    pace = 1.0 + p.pace_k * max(0.0, abs_norm - p.soft_inv) / denom
    pace = float(np.clip(pace, 1.0, p.pace_max))
    if in_hard or at_cap:
        pace = float(p.pace_max)

    cross = 0.0
    if in_hard:
        # Signed taker: reduce inventory toward 0
        cross = -np.sign(inv) * p.cross_frac * abs_inv
        if abs(inv) < 1e-15:
            cross = 0.0

    return InventoryState(
        inventory_norm=float(norm),
        in_soft=bool(in_soft),
        in_hard=bool(in_hard),
        at_cap=bool(at_cap),
        inventory_pace_mult=pace,
        cross_unwind=float(cross),
    )


def apply_kill_latch(
    *,
    skew: float,
    spread_mult: float,
    inventory_pace_mult: float,
    params: StrategyParams | None = None,
) -> tuple[float, float, float]:
    """Force flat skew, max spread, max pace when kill latch is set (SCORECARD hooks)."""
    p = params or StrategyParams()
    return 0.0, float(p.spread_mult_max), float(p.pace_max)


__all__ = ["InventoryState", "apply_kill_latch", "inventory_zones"]
