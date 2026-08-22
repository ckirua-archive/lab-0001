"""Soft/hard inventory bands + adverse-side pause (deribit inventory_withdraw pattern).

Behind ``HYPE_MM_INVENTORY_WITHDRAW=1`` (paper default on via research-tune).
Long inventory → pause bids (stop adding); short → pause asks. Hard band only
allows reducing fills.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

DEFAULT_ENABLED = False
DEFAULT_SOFT_FRAC = 0.5
DEFAULT_HARD_FRAC = 1.0
DEFAULT_WITHDRAW_SOFT = 0.55
DEFAULT_WITHDRAW_HARD = 0.90

NoTradeSide = Literal["bid", "ask"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class InventoryBands:
    soft_frac: float = DEFAULT_SOFT_FRAC
    hard_frac: float = DEFAULT_HARD_FRAC
    max_position_coin: float = 20.0
    withdraw: bool = DEFAULT_ENABLED
    withdraw_soft: float = DEFAULT_WITHDRAW_SOFT
    withdraw_hard: float = DEFAULT_WITHDRAW_HARD

    @classmethod
    def from_env(
        cls, *, soft_frac: float, hard_frac: float, max_position_coin: float
    ) -> "InventoryBands":
        soft_w = min(
            0.99,
            max(0.05, _env_float("HYPE_MM_INVENTORY_WITHDRAW_SOFT_FRAC", DEFAULT_WITHDRAW_SOFT)),
        )
        hard_w = min(
            1.5,
            max(soft_w, _env_float("HYPE_MM_INVENTORY_WITHDRAW_HARD_FRAC", DEFAULT_WITHDRAW_HARD)),
        )
        return cls(
            soft_frac=max(0.05, min(1.0, float(soft_frac))),
            hard_frac=max(float(soft_frac), float(hard_frac)),
            max_position_coin=max(1e-9, float(max_position_coin)),
            withdraw=_env_bool("HYPE_MM_INVENTORY_WITHDRAW", DEFAULT_ENABLED),
            withdraw_soft=soft_w,
            withdraw_hard=hard_w,
        )

    @property
    def soft_coin(self) -> float:
        return self.soft_frac * self.max_position_coin

    @property
    def hard_coin(self) -> float:
        return self.hard_frac * self.max_position_coin


@dataclass(frozen=True)
class InventoryDecision:
    soft: bool
    hard: bool
    no_trade_bid: bool
    no_trade_ask: bool
    clip_mult: float
    reason: str = ""

    @property
    def no_trade_side(self) -> NoTradeSide | None:
        if self.no_trade_bid and not self.no_trade_ask:
            return "bid"
        if self.no_trade_ask and not self.no_trade_bid:
            return "ask"
        return None


def evaluate_inventory(position_coin: float, bands: InventoryBands) -> InventoryDecision:
    """Soft shrink + optional adverse-side pause; hard = reduce-only."""
    pos = float(position_coin)
    soft = bands.soft_coin
    hard = bands.hard_coin
    ap = abs(pos)
    soft_hit = ap >= soft - 1e-12
    hard_hit = ap >= hard - 1e-12

    no_bid = False
    no_ask = False
    clip_mult = 1.0
    reason = "ok"

    if hard_hit:
        no_bid = pos >= 0.0
        no_ask = pos <= 0.0
        clip_mult = 0.35
        reason = "inv_hard_reduce_only"
    elif soft_hit:
        clip_mult = 0.5
        reason = "inv_soft_shrink"
        if bands.withdraw:
            q_frac = ap / max(soft, 1e-12)
            if q_frac >= bands.withdraw_hard:
                if pos > 0.0:
                    no_bid = True
                elif pos < 0.0:
                    no_ask = True
                clip_mult = min(clip_mult, 0.35)
                reason = "inv_withdraw_near_fuse"
            elif q_frac >= bands.withdraw_soft:
                if pos > 0.0:
                    no_bid = True
                    reason = "inv_withdraw_long_pause_bid"
                elif pos < 0.0:
                    no_ask = True
                    reason = "inv_withdraw_short_pause_ask"
                span = max(1e-9, bands.withdraw_hard - bands.withdraw_soft)
                frac = min(1.0, max(0.0, (q_frac - bands.withdraw_soft) / span))
                clip_mult = min(clip_mult, 1.0 - 0.5 * frac)

    if not math.isfinite(pos):
        return InventoryDecision(
            soft=False,
            hard=False,
            no_trade_bid=True,
            no_trade_ask=True,
            clip_mult=0.0,
            reason="bad_pos",
        )

    return InventoryDecision(
        soft=soft_hit,
        hard=hard_hit,
        no_trade_bid=no_bid,
        no_trade_ask=no_ask,
        clip_mult=float(clip_mult),
        reason=reason,
    )
