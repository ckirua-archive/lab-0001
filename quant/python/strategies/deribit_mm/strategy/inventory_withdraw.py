"""Ait-Sahalia inventory-threshold quote withdraw (soft cancel before hard fuse).

Pure helpers behind ``DERIBIT_MM_INVENTORY_WITHDRAW=0`` (default **off**).
Soft-cancels the inventory-worsening quote side when |net| / soft_band clears
a threshold, *before* discrete-hedge / hard Delta fuse. Distinct from Sepp/
Carr discrete hedge (which targets flatten); this is quote-side only.

Paper: Ait-Sahalia / HF MM inventory (AR: ``Market Making Papers/High_Frequency_Market_Making``).

Typical call site::

    cfg = InventoryWithdrawConfig.from_env()
    d = evaluate_inventory_withdraw(net_delta, soft_band_btc, config=cfg)
    if d.no_trade_bid:
        intent.bids.clear()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

DEFAULT_ENABLED = False
DEFAULT_SOFT_FRAC = 0.55
DEFAULT_HARD_FRAC = 0.90

NoTradeSide = Literal["bid", "ask"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def inventory_withdraw_enabled() -> bool:
    """``DERIBIT_MM_INVENTORY_WITHDRAW=1`` turns soft withdraw on (default off)."""
    return _env_bool("DERIBIT_MM_INVENTORY_WITHDRAW", DEFAULT_ENABLED)


@dataclass(frozen=True)
class InventoryWithdrawConfig:
    """Env-driven soft inventory quote-withdraw knobs."""

    enabled: bool = DEFAULT_ENABLED
    soft_frac: float = DEFAULT_SOFT_FRAC
    hard_frac: float = DEFAULT_HARD_FRAC

    @classmethod
    def from_env(cls) -> InventoryWithdrawConfig:
        soft = min(
            0.99,
            max(0.05, _env_float("DERIBIT_MM_INVENTORY_WITHDRAW_SOFT_FRAC", DEFAULT_SOFT_FRAC)),
        )
        hard = min(
            1.5,
            max(soft, _env_float("DERIBIT_MM_INVENTORY_WITHDRAW_HARD_FRAC", DEFAULT_HARD_FRAC)),
        )
        return cls(enabled=inventory_withdraw_enabled(), soft_frac=soft, hard_frac=hard)


@dataclass(frozen=True)
class InventoryWithdrawDecision:
    """Quote-side cancel recommendation (never forces flatten)."""

    q_frac: float
    no_trade_bid: bool
    no_trade_ask: bool
    size_mult: float
    reason: str = ""

    @property
    def no_trade_side(self) -> NoTradeSide | None:
        if self.no_trade_bid and not self.no_trade_ask:
            return "bid"
        if self.no_trade_ask and not self.no_trade_bid:
            return "ask"
        return None


_NEUTRAL = InventoryWithdrawDecision(
    q_frac=0.0,
    no_trade_bid=False,
    no_trade_ask=False,
    size_mult=1.0,
    reason="disabled",
)


def evaluate_inventory_withdraw(
    net_delta_btc: float,
    soft_band_btc: float,
    *,
    config: InventoryWithdrawConfig | None = None,
) -> InventoryWithdrawDecision:
    """Cancel adverse side when |net| / soft exceeds soft_frac.

    Long inventory (net > 0) -> cancel bids (stop adding); short -> cancel asks.
    At hard_frac, thin both sides via size_mult (still not a hard fuse).
    """
    cfg = config or InventoryWithdrawConfig.from_env()
    if not cfg.enabled:
        return _NEUTRAL

    soft = float(soft_band_btc)
    net = float(net_delta_btc)
    if not math.isfinite(soft) or soft <= 0.0 or not math.isfinite(net):
        return InventoryWithdrawDecision(
            q_frac=0.0,
            no_trade_bid=False,
            no_trade_ask=False,
            size_mult=1.0,
            reason="bad_band",
        )

    q_frac = abs(net) / soft
    no_bid = False
    no_ask = False
    size_mult = 1.0
    reason = "ok"

    if q_frac >= cfg.hard_frac:
        if net > 0.0:
            no_bid = True
        elif net < 0.0:
            no_ask = True
        size_mult = 0.35
        reason = "inv_withdraw_near_fuse"
    elif q_frac >= cfg.soft_frac:
        if net > 0.0:
            no_bid = True
            reason = "inv_withdraw_long_pause_bid"
        elif net < 0.0:
            no_ask = True
            reason = "inv_withdraw_short_pause_ask"
        span = max(1e-9, cfg.hard_frac - cfg.soft_frac)
        frac = min(1.0, max(0.0, (q_frac - cfg.soft_frac) / span))
        size_mult = 1.0 - 0.5 * frac

    return InventoryWithdrawDecision(
        q_frac=float(q_frac),
        no_trade_bid=no_bid,
        no_trade_ask=no_ask,
        size_mult=float(size_mult),
        reason=reason,
    )
