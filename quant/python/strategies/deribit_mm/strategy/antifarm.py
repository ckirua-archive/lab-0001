"""Reverse-fill antifarm guard (ported from Kraken MM; Deribit paper-first).

After a maker fill, block reverse quotes that would pay less than the required
edge (2×maker + buffer, or ``min_edge_bps``). Behind ``DERIBIT_MM_ANTIFARM=0``
(default **off**).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

BP = 1e-4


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


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class LastFill:
    instrument: str
    side: str
    price: float
    mono: float
    ts: float = 0.0


@dataclass(frozen=True)
class AntifarmConfig:
    enabled: bool = False
    cooldown_s: float = 60.0
    min_edge_bps: float = 4.0
    maker_fee_bps: float = 1.5
    fee_buffer_bps: float = 0.5
    ban_ticks: int = 2
    memory_ttl_s: float = 900.0
    memory_max_fills: int = 64

    @property
    def required_edge_bps(self) -> float:
        return max(
            0.0,
            float(self.min_edge_bps),
            2.0 * max(0.0, float(self.maker_fee_bps))
            + max(0.0, float(self.fee_buffer_bps)),
        )

    @classmethod
    def from_env(cls) -> AntifarmConfig:
        return cls(
            enabled=_env_bool("DERIBIT_MM_ANTIFARM", False),
            cooldown_s=max(0.0, _env_float("DERIBIT_MM_ANTIFARM_COOLDOWN_S", 60.0)),
            min_edge_bps=_env_float("DERIBIT_MM_ANTIFARM_MIN_EDGE_BPS", 4.0),
            maker_fee_bps=_env_float("DERIBIT_MM_MAKER_FEE_BPS", 1.5),
            fee_buffer_bps=_env_float("DERIBIT_MM_FEE_BUFFER_BPS", 0.5),
            ban_ticks=max(0, _env_int("DERIBIT_MM_ANTIFARM_BAN_TICKS", 2)),
            memory_ttl_s=max(1.0, _env_float("DERIBIT_MM_ANTIFARM_TTL_S", 900.0)),
            memory_max_fills=max(1, _env_int("DERIBIT_MM_ANTIFARM_MAX_FILLS", 64)),
        )


def opposite_side(side: str) -> str:
    value = str(side).lower()
    if value in ("buy", "bid", "long", "b"):
        return "sell"
    if value in ("sell", "ask", "short", "s"):
        return "buy"
    return ""


def reverse_gross_edge_bps(fill: LastFill, side: str, price: float) -> float | None:
    proposed = opposite_side(opposite_side(side))
    if proposed != opposite_side(fill.side) or float(fill.price) <= 0:
        return None
    if proposed == "buy":
        return (float(fill.price) - float(price)) / float(fill.price) / BP
    return (float(price) - float(fill.price)) / float(fill.price) / BP


def reverse_cap_price(
    fill: LastFill, *, tick: float, min_edge_bps: float, ban_ticks: int
) -> tuple[str, float]:
    from deribit_mm.strategy.engine import ticksize_ceil, ticksize_floor

    px = float(fill.price)
    edge = max(0.0, float(min_edge_bps)) * BP
    tick = max(0.0, float(tick))
    tick_ban = max(0, int(ban_ticks)) * tick
    side = opposite_side(fill.side)
    if side == "buy":
        bound = min(px * (1.0 - edge), px - tick_ban) if tick_ban else px * (1.0 - edge)
        return side, ticksize_floor(bound, tick) if tick else bound
    if side == "sell":
        bound = max(px * (1.0 + edge), px + tick_ban) if tick_ban else px * (1.0 + edge)
        return side, ticksize_ceil(bound, tick) if tick else bound
    return "", 0.0


def unsafe_reverse(
    fill: LastFill,
    *,
    side: str,
    price: float,
    now_mono: float,
    tick: float,
    cfg: AntifarmConfig,
    ttl_s: float | None = None,
) -> tuple[bool, float | None, float]:
    edge = reverse_gross_edge_bps(fill, side, price)
    age = float(now_mono) - float(fill.mono)
    ttl = float(cfg.memory_ttl_s if ttl_s is None else ttl_s)
    if edge is None or age < 0.0 or age > ttl:
        return False, edge, 0.0
    constrained, bound = reverse_cap_price(
        fill,
        tick=tick,
        min_edge_bps=cfg.required_edge_bps,
        ban_ticks=cfg.ban_ticks,
    )
    unsafe = (
        float(price) > bound + 1e-12
        if constrained == "buy"
        else float(price) < bound - 1e-12
    )
    return unsafe, edge, bound


def apply_antifarm(
    intent: Any,
    fill: LastFill | None,
    *,
    now_mono: float,
    tick: float,
    cfg: AntifarmConfig,
) -> tuple[Any, str | None]:
    """Filter unsafe reverse layers; step remaining to antifarm-safe bound."""
    if not cfg.enabled or fill is None:
        return intent, None
    name = str(getattr(intent, "instrument_name", "") or "")
    if fill.instrument != name:
        return intent, None
    if float(now_mono) - fill.mono > cfg.cooldown_s:
        return intent, None
    side, bound = reverse_cap_price(
        fill,
        tick=tick,
        min_edge_bps=cfg.required_edge_bps,
        ban_ticks=cfg.ban_ticks,
    )
    blocked: list[float] = []
    if side == "buy":
        safe = [ly for ly in intent.bids if float(ly.price) <= bound + 1e-12]
        blocked = [float(ly.price) for ly in intent.bids if float(ly.price) > bound + 1e-12]
        intent.bids = safe
    elif side == "sell":
        safe = [ly for ly in intent.asks if float(ly.price) >= bound - 1e-12]
        blocked = [float(ly.price) for ly in intent.asks if float(ly.price) < bound - 1e-12]
        intent.asks = safe
    if not blocked:
        return intent, None
    intent.reason = f"{intent.reason}+antifarm" if intent.reason else "antifarm"
    age = float(now_mono) - fill.mono
    return intent, (
        f"side={side} fill_side={fill.side} fill_px={fill.price:.8g} "
        f"proposed_px={blocked[0]:.8g} required_edge_bps={cfg.required_edge_bps:.2f} "
        f"bound={bound:.8g} age_s={age:.3f} blocked={len(blocked)}"
    )
