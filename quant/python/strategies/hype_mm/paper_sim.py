"""Simple mid-cross paper fills against resting join_as quotes."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PaperState:
    position_coin: float = 0.0
    realized_pnl_usd: float = 0.0
    fills: list[dict[str, Any]] = field(default_factory=list)
    quote_bid: float | None = None
    quote_ask: float | None = None
    last_mid: float | None = None


def apply_mid_cross(
    state: PaperState,
    *,
    mid: float,
    clip: float,
    max_position: float,
    allow_buy: bool = True,
    allow_sell: bool = True,
) -> dict[str, Any] | None:
    """If mid crosses our bid/ask, take a paper maker fill at the quote.

    ``allow_buy`` / ``allow_sell`` enforce tox / inventory one-side pauses.
    """
    if not math.isfinite(mid) or mid <= 0:
        return None
    fill = None
    if allow_buy and state.quote_bid is not None and mid <= state.quote_bid:
        size = min(clip, max(0.0, max_position - state.position_coin))
        if size > 0:
            fill = _fill(state, side="buy", px=state.quote_bid, sz=size, mid=mid)
    elif allow_sell and state.quote_ask is not None and mid >= state.quote_ask:
        size = min(clip, max(0.0, max_position + state.position_coin))
        if size > 0:
            fill = _fill(state, side="sell", px=state.quote_ask, sz=size, mid=mid)
    state.last_mid = mid
    return fill


def _fill(
    state: PaperState, *, side: str, px: float, sz: float, mid: float
) -> dict[str, Any]:
    signed = sz if side == "buy" else -sz
    if state.last_mid is not None and state.position_coin != 0.0:
        state.realized_pnl_usd += state.position_coin * (mid - state.last_mid)
    state.position_coin += signed
    row = {
        "ts": time.time(),
        "fill_id": uuid.uuid4().hex[:16],
        "side": side,
        "price": px,
        "size": sz,
        "mid": mid,
        "position_coin": state.position_coin,
        "src": "paper_mid_cross",
    }
    state.fills.append(row)
    return row
