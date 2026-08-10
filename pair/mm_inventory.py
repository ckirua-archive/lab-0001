"""Volatility and risk-budget sizing for band-depth market making."""
from __future__ import annotations
from dataclasses import dataclass
import math

@dataclass(frozen=True, slots=True)
class RiskConfig:
    equity_usdc: float = 100.0
    max_leverage: float = 2.0
    daily_loss_limit_usdc: float = 3.0
    holding_snapshots: int = 30
    min_horizon_vol_bps: float = 10.0
    max_clip_base: float = 1.0

@dataclass(frozen=True, slots=True)
class InventoryPlan:
    max_notional: float
    max_inventory_base: float
    bid_size: float
    ask_size: float
    inventory_fraction: float

def plan(mid: float, horizon_vol: float, inventory: float, risk: RiskConfig) -> InventoryPlan:
    """Limit exposure by both leverage and loss budget; skew clips against inventory."""
    if mid <= 0.0:
        raise ValueError("mid must be positive")
    move = max(horizon_vol, risk.min_horizon_vol_bps * 1e-4)
    leverage_notional = risk.equity_usdc * risk.max_leverage
    loss_budget_notional = risk.daily_loss_limit_usdc / move
    max_notional = min(leverage_notional, loss_budget_notional)
    max_inventory = max_notional / mid
    fraction = inventory / max_inventory if max_inventory else 0.0
    # Quote normally at zero inventory; linearly suppress the side increasing risk.
    bid_size = risk.max_clip_base * max(0.0, 1.0 - max(fraction, 0.0))
    ask_size = risk.max_clip_base * max(0.0, 1.0 - max(-fraction, 0.0))
    return InventoryPlan(max_notional, max_inventory, bid_size, ask_size, fraction)
