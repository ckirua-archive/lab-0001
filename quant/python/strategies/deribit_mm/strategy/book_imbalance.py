"""Cartea-Donnelly-Jaimungal best-book volume imbalance rho side-filter.

Pure helpers behind ``DERIBIT_MM_RHO_FILTER=0`` (default **off**). Not wired
to LIVE; sim / paper / offline only until a paper unit clears.

Paper: Cartea, Donnelly, Jaimungal -- *Enhancing Trading Strategies with Order Book
Signals* (AR: ``MM Papers/Enhancing_Trading_Strategies_with_Order_Book_Signals``).

Best-level volume imbalance::

    rho = (V^b - V^a) / (V^b + V^a)

Buckets |rho| >= 1/3 (buy-heavy / sell-heavy) -> pause the adverse resting side
(buy-heavy -> pause asks; sell-heavy -> pause bids), optionally widen.

Typical call site::

    cfg = RhoFilterConfig.from_env()
    d = evaluate_rho(bid_size, ask_size, config=cfg)
    if d.no_trade_bid:
        intent.bids.clear()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_BUCKET = 1.0 / 3.0
DEFAULT_WIDEN_BPS = 2.0
DEFAULT_MIN_DEPTH = 1e-8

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


def rho_filter_enabled() -> bool:
    """``DERIBIT_MM_RHO_FILTER=1`` turns the gate on (default off)."""
    return _env_bool("DERIBIT_MM_RHO_FILTER", DEFAULT_ENABLED)


@dataclass(frozen=True)
class RhoFilterConfig:
    """Env-driven knobs for best-book rho side-filter."""

    enabled: bool = DEFAULT_ENABLED
    bucket: float = DEFAULT_BUCKET
    widen_bps: float = DEFAULT_WIDEN_BPS
    min_depth: float = DEFAULT_MIN_DEPTH

    @classmethod
    def from_env(cls) -> RhoFilterConfig:
        return cls(
            enabled=rho_filter_enabled(),
            bucket=min(
                0.99,
                max(0.05, _env_float("DERIBIT_MM_RHO_FILTER_BUCKET", DEFAULT_BUCKET)),
            ),
            widen_bps=max(
                0.0, _env_float("DERIBIT_MM_RHO_FILTER_WIDEN_BPS", DEFAULT_WIDEN_BPS)
            ),
            min_depth=max(
                0.0, _env_float("DERIBIT_MM_RHO_FILTER_MIN_DEPTH", DEFAULT_MIN_DEPTH)
            ),
        )


@dataclass(frozen=True)
class RhoDecision:
    """Recommendation: one-side pause and/or half-spread widen."""

    rho: float
    no_trade_bid: bool
    no_trade_ask: bool
    widen_half_spread_bps: float
    reason: str = ""

    @property
    def no_trade_side(self) -> NoTradeSide | None:
        if self.no_trade_bid and not self.no_trade_ask:
            return "bid"
        if self.no_trade_ask and not self.no_trade_bid:
            return "ask"
        return None


_NEUTRAL = RhoDecision(
    rho=0.0,
    no_trade_bid=False,
    no_trade_ask=False,
    widen_half_spread_bps=0.0,
    reason="disabled",
)


def book_rho(bid_size: float, ask_size: float) -> float:
    """Signed best-book volume imbalance in [-1, 1], or 0 if thin."""
    vb = float(bid_size)
    va = float(ask_size)
    if not math.isfinite(vb) or not math.isfinite(va):
        return 0.0
    vb = max(0.0, vb)
    va = max(0.0, va)
    tot = vb + va
    if tot <= 0.0:
        return 0.0
    return (vb - va) / tot


def evaluate_rho(
    bid_size: float,
    ask_size: float,
    *,
    config: RhoFilterConfig | None = None,
) -> RhoDecision:
    """Pause adverse side when |rho| clears the Cartea +/-1/3 bucket."""
    cfg = config or RhoFilterConfig.from_env()
    if not cfg.enabled:
        return _NEUTRAL

    vb = float(bid_size) if math.isfinite(float(bid_size)) else 0.0
    va = float(ask_size) if math.isfinite(float(ask_size)) else 0.0
    vb = max(0.0, vb)
    va = max(0.0, va)
    if vb + va < cfg.min_depth:
        return RhoDecision(
            rho=0.0,
            no_trade_bid=False,
            no_trade_ask=False,
            widen_half_spread_bps=0.0,
            reason="thin_book",
        )

    rho = book_rho(vb, va)
    no_bid = False
    no_ask = False
    widen = 0.0
    reason = "ok"

    if rho >= cfg.bucket:
        no_ask = True
        widen = float(cfg.widen_bps)
        reason = "rho_buy_heavy_pause_ask"
    elif rho <= -cfg.bucket:
        no_bid = True
        widen = float(cfg.widen_bps)
        reason = "rho_sell_heavy_pause_bid"

    return RhoDecision(
        rho=float(rho),
        no_trade_bid=no_bid,
        no_trade_ask=no_ask,
        widen_half_spread_bps=float(widen),
        reason=reason,
    )
