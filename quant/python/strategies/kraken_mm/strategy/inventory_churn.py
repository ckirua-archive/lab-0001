"""Inventory flip / PF+FF same-L0 churn mitigations (env-gated; default off).

Knobs (see MmConfig / ETH drop-in):
- ``KRAKEN_MM_FLIP_COOLDOWN_S`` — after net crosses through flat into the
  opposite sign, blank non-RO quotes on the *new* add side for N seconds.
- ``KRAKEN_MM_INV_SKEW_LOADED_MULT`` — multiply inv/port skew when |net|>0.
- ``KRAKEN_MM_PF_FIRST`` + ``KRAKEN_MM_FF_JOIN_EXTRA_BPS`` — stagger dated
  FF L0 outside the join (PF keeps tight join).
- ``KRAKEN_MM_FF_SKIP_ADD`` — with PF_FIRST, blank FF non-RO add when invented.

No I/O. Runner owns per-underlying ``FlipCooldownState``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer, push_outside_bps

EPS_NET = 1e-12


@dataclass
class FlipCooldownState:
    """Per-underlying flip-through-flat latch."""

    prev_sign: int = 0  # -1, 0, +1
    flat_from: int | None = None  # sign before hitting flat
    block_until: float = 0.0
    block_add_side: str | None = None  # "bid" | "ask"


def net_sign(net: float, *, eps: float = EPS_NET) -> int:
    n = float(net)
    if n > eps:
        return 1
    if n < -eps:
        return -1
    return 0


def add_side_for_sign(sign: int) -> str | None:
    """Inventory-increasing side: long → bid, short → ask."""
    if sign > 0:
        return "bid"
    if sign < 0:
        return "ask"
    return None


def update_flip_cooldown(
    state: FlipCooldownState,
    *,
    net: float,
    now: float,
    cooldown_s: float,
    eps: float = EPS_NET,
) -> FlipCooldownState:
    """Advance flip latch; arm block when leaving flat onto the opposite side.

    Crossing ``+ → −`` or ``− → +`` in one step also arms (through-flat).
    ``cooldown_s <= 0`` leaves state tracking signs but never arms a block.
    """
    sign = net_sign(net, eps=eps)
    prev = int(state.prev_sign)
    flat_from = state.flat_from
    block_until = float(state.block_until)
    block_side = state.block_add_side
    cd = max(0.0, float(cooldown_s))

    def _arm(new_sign: int) -> None:
        nonlocal block_until, block_side
        side = add_side_for_sign(new_sign)
        if side is None or cd <= 0.0:
            return
        block_until = float(now) + cd
        block_side = side

    if prev != 0 and sign == 0:
        flat_from = prev
    elif prev == 0 and sign != 0:
        if flat_from is not None and sign != int(flat_from):
            _arm(sign)
        flat_from = None
    elif prev != 0 and sign != 0 and sign != prev:
        # Direct flip through flat in one poll.
        _arm(sign)
        flat_from = None

    if block_until > 0.0 and float(now) >= block_until:
        block_until = 0.0
        block_side = None

    return FlipCooldownState(
        prev_sign=sign,
        flat_from=flat_from,
        block_until=block_until,
        block_add_side=block_side,
    )


def active_flip_block_side(
    state: FlipCooldownState, *, now: float
) -> str | None:
    if state.block_add_side and float(state.block_until) > float(now):
        return state.block_add_side
    return None


def _keep_ro_only(layers: Iterable[QuoteLayer]) -> list[QuoteLayer]:
    return [ly for ly in layers if ly.reduce_only]


def apply_flip_block(intent: QuoteIntent, block_add_side: str | None) -> QuoteIntent:
    """Blank non-RO layers on the blocked add side (RO close kept)."""
    if not block_add_side:
        return intent
    side = str(block_add_side).strip().lower()
    if side == "bid":
        intent.bids = _keep_ro_only(intent.bids)
    elif side == "ask":
        intent.asks = _keep_ro_only(intent.asks)
    if not intent.bids and not intent.asks:
        intent.no_trade = True
        intent.reason = "flip_cooldown"
    elif intent.reason in (
        "as_join",
        "as_skew",
        "wide_book_join",
        "quote",
        "",
        "early_soft",
        "inv_outer_first",
    ):
        intent.reason = "flip_cooldown"
    return intent


def apply_ff_skip_add(
    intent: QuoteIntent,
    *,
    net: float,
    is_perp: bool,
    enabled: bool,
    eps: float = EPS_NET,
) -> QuoteIntent:
    """When invented, blank FF non-RO add side (PF keeps the join stack)."""
    if not enabled or is_perp:
        return intent
    sign = net_sign(net, eps=eps)
    side = add_side_for_sign(sign)
    if side is None:
        return intent
    before_b, before_a = len(intent.bids), len(intent.asks)
    if side == "bid":
        intent.bids = _keep_ro_only(intent.bids)
    else:
        intent.asks = _keep_ro_only(intent.asks)
    if (len(intent.bids), len(intent.asks)) != (before_b, before_a):
        if intent.reason in (
            "as_join",
            "as_skew",
            "wide_book_join",
            "quote",
            "",
            "early_soft",
            "inv_outer_first",
            "flip_cooldown",
            "ff_stagger",
        ):
            intent.reason = "ff_skip_add"
    if not intent.bids and not intent.asks:
        intent.no_trade = True
        intent.reason = intent.reason or "ff_skip_add"
    return intent


def apply_ff_join_stagger(
    intent: QuoteIntent,
    *,
    mid: float,
    tick: float,
    extra_bps: float,
    is_perp: bool,
    enabled: bool,
) -> QuoteIntent:
    """Push dated FF L0 outside mid by ``extra_bps`` (PF unchanged)."""
    if not enabled or is_perp:
        return intent
    extra = max(0.0, float(extra_bps))
    m = float(mid)
    if extra <= 0.0 or m <= 0.0:
        return intent
    t = max(0.0, float(tick))

    def _rep(ly: QuoteLayer) -> QuoteLayer:
        if int(ly.layer) != 0:
            return ly
        px = push_outside_bps(
            float(ly.price), side=ly.side, mid=m, tick=t, extra_bps=extra
        )
        if abs(px - float(ly.price)) < 1e-15:
            return ly
        return replace(ly, price=float(px))

    intent.bids = [_rep(ly) for ly in intent.bids]
    intent.asks = [_rep(ly) for ly in intent.asks]
    if intent.reason in (
        "as_join",
        "as_skew",
        "wide_book_join",
        "quote",
        "",
    ):
        intent.reason = "ff_stagger"
    return intent


def scale_skew_bps(skew_bps: float, *, net: float, mult: float, eps: float = EPS_NET) -> float:
    """Multiply skew when inventory is non-flat (stronger lean when short/long)."""
    m = float(mult)
    if m == 1.0 or abs(m - 1.0) < 1e-15:
        return float(skew_bps)
    if abs(float(net)) <= eps:
        return float(skew_bps)
    if m <= 0.0:
        return float(skew_bps)
    return float(skew_bps) * m
