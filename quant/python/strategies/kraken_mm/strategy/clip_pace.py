"""Clip pace / anti-stack (research ``B_clip_schedule``) — env-gated, default OFF.

User binding intent: *Enter slower. Don't push the same price level until max
size — if we do, we get adversed for long.*

Maps bakeoff arm ``B_clip_schedule``:
  - leaner entry clip (``CLIP_PACE_CLIP_MULT`` vs configured ``clip_coin``)
  - max notional per same-side price band (bps) per time window
  - optional post-fill trail away from the filled tick (``C_flow_trail``)

Enable only on dedicated paper units. Production LIVE drop-ins must not set
``KRAKEN_MM_CLIP_PACE=1`` without an explicit promote ask.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer, tick_ceil, tick_floor

BPS = 1e-4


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
class ClipPaceConfig:
    """Knobs for slower entry + same-level size cap.

    Defaults match bakeoff ``B_clip_schedule`` once ``enabled=True``.
    """

    enabled: bool = False
    # Enter slower: scale engine clip before quoting (0.5 = half micro-join).
    clip_mult: float = 0.5
    # Don't reload full size in a micro-range: max notional / band / window.
    band_cap: bool = True
    band_bps: float = 5.0
    band_window_s: float = 15.0
    # Cap = max(clip*mid*band_max_mult, clip*mid) — bakeoff used 1.5.
    band_max_mult: float = 1.5
    # Optional: after fill, shift same-side quotes away from filled tick.
    flow_trail: bool = False
    trail_bps: float = 4.0
    trail_ttl_s: float = 8.0

    @classmethod
    def from_env(cls) -> ClipPaceConfig:
        enabled = _env_bool("KRAKEN_MM_CLIP_PACE", False)
        return cls(
            enabled=enabled,
            clip_mult=max(0.05, min(1.0, _env_float("KRAKEN_MM_CLIP_PACE_CLIP_MULT", 0.5))),
            band_cap=_env_bool("KRAKEN_MM_CLIP_PACE_BAND_CAP", True) if enabled else False,
            band_bps=max(0.5, _env_float("KRAKEN_MM_CLIP_PACE_BAND_BPS", 5.0)),
            band_window_s=max(1.0, _env_float("KRAKEN_MM_CLIP_PACE_WINDOW_S", 15.0)),
            band_max_mult=max(
                0.5, _env_float("KRAKEN_MM_CLIP_PACE_BAND_MAX_MULT", 1.5)
            ),
            flow_trail=_env_bool("KRAKEN_MM_CLIP_PACE_FLOW_TRAIL", False),
            trail_bps=max(0.0, _env_float("KRAKEN_MM_CLIP_PACE_TRAIL_BPS", 4.0)),
            trail_ttl_s=max(0.0, _env_float("KRAKEN_MM_CLIP_PACE_TRAIL_TTL_S", 8.0)),
        )


@dataclass
class ClipPaceFill:
    ts: float
    side: str  # buy | sell
    price: float
    notional: float
    size: float = 0.0


@dataclass
class ClipPaceState:
    """Per-process recent fills for band accounting + trail."""

    recent: Deque[ClipPaceFill] = field(default_factory=lambda: deque(maxlen=256))
    last_fill_px: float | None = None
    last_fill_side: str | None = None
    last_fill_ts: float | None = None


def effective_clip_coin(base_clip: float, cfg: ClipPaceConfig) -> float:
    """Leaner entry clip when pace is on."""
    clip = max(1e-12, float(base_clip))
    if not cfg.enabled:
        return clip
    return max(1e-12, clip * float(cfg.clip_mult))


def record_clip_pace_fill(
    state: ClipPaceState,
    *,
    side: str,
    price: float,
    size: float,
    ts: float,
    reduce_only: bool = False,
) -> None:
    """Record a maker fill for band-cap accounting (skip RO flatten)."""
    if reduce_only:
        return
    side_n = str(side).strip().lower()
    if side_n in ("bid", "b", "long"):
        side_n = "buy"
    elif side_n in ("ask", "a", "short"):
        side_n = "sell"
    if side_n not in ("buy", "sell"):
        return
    px = float(price)
    sz = abs(float(size))
    if px <= 0 or sz <= 0:
        return
    state.recent.append(
        ClipPaceFill(ts=float(ts), side=side_n, price=px, notional=px * sz, size=sz)
    )
    state.last_fill_px = px
    state.last_fill_side = side_n
    state.last_fill_ts = float(ts)


def _prune(state: ClipPaceState, *, now: float, window_s: float) -> None:
    while state.recent and now - state.recent[0].ts > window_s:
        state.recent.popleft()


def apply_band_cap(
    layers: Iterable[QuoteLayer],
    *,
    state: ClipPaceState,
    cfg: ClipPaceConfig,
    mid: float,
    clip: float,
    now: float,
) -> tuple[list[QuoteLayer], list[str]]:
    """Shrink / drop quotes that would reload past band notional cap."""
    notes: list[str] = []
    if not cfg.enabled or not cfg.band_cap or mid <= 0:
        return list(layers), notes
    _prune(state, now=now, window_s=cfg.band_window_s)
    cap = max(clip * mid * cfg.band_max_mult, clip * mid)
    out: list[QuoteLayer] = []
    for ly in layers:
        used = 0.0
        for f in state.recent:
            if now - f.ts > cfg.band_window_s:
                continue
            if f.side != ly.side:
                continue
            if abs(f.price - ly.price) / mid * 1e4 <= cfg.band_bps:
                used += f.notional
        room = cap - used
        if room <= 0:
            notes.append(
                f"drop {ly.side}@{ly.price:.8g} used={used:.4f} cap={cap:.4f}"
            )
            continue
        max_sz = room / max(ly.price, 1e-12)
        if ly.size <= max_sz + 1e-15:
            out.append(ly)
        else:
            notes.append(
                f"shrink {ly.side}@{ly.price:.8g} {ly.size:.6g}->{max_sz:.6g} "
                f"used={used:.4f} cap={cap:.4f}"
            )
            out.append(
                QuoteLayer(
                    side=ly.side,
                    price=ly.price,
                    size=float(max_sz),
                    layer=ly.layer,
                    reduce_only=ly.reduce_only,
                )
            )
    return out, notes


def apply_flow_trail(
    layers: Iterable[QuoteLayer],
    *,
    state: ClipPaceState,
    cfg: ClipPaceConfig,
    mid: float,
    tick: float,
    now: float,
) -> tuple[list[QuoteLayer], int]:
    """After fill, requote same side away from the filled micro-range."""
    if (
        not cfg.enabled
        or not cfg.flow_trail
        or state.last_fill_px is None
        or state.last_fill_side is None
        or mid <= 0
    ):
        return list(layers), 0
    if state.last_fill_ts is not None and cfg.trail_ttl_s > 0:
        if now - float(state.last_fill_ts) > cfg.trail_ttl_s:
            return list(layers), 0
    shift = mid * cfg.trail_bps * BPS
    tick = max(0.0, float(tick))
    shifts = 0
    out: list[QuoteLayer] = []
    for ly in layers:
        if ly.side != state.last_fill_side:
            out.append(ly)
            continue
        if ly.side == "buy":
            new_px = min(ly.price, float(state.last_fill_px) - shift)
            new_px = tick_floor(new_px, tick) if tick else new_px
        else:
            new_px = max(ly.price, float(state.last_fill_px) + shift)
            new_px = tick_ceil(new_px, tick) if tick else new_px
        if abs(new_px - ly.price) > 1e-12:
            shifts += 1
        out.append(
            QuoteLayer(
                side=ly.side,
                price=float(new_px),
                size=ly.size,
                layer=ly.layer,
                reduce_only=ly.reduce_only,
            )
        )
    return out, shifts


def apply_clip_pace(
    intent: QuoteIntent,
    state: ClipPaceState,
    *,
    cfg: ClipPaceConfig,
    mid: float,
    tick: float,
    clip_coin: float,
    now: float,
) -> tuple[QuoteIntent, str | None]:
    """Apply lean sizing already done upstream; enforce band cap + optional trail."""
    if not cfg.enabled:
        return intent, None
    layers = list(intent.bids) + list(intent.asks)
    layers, band_notes = apply_band_cap(
        layers,
        state=state,
        cfg=cfg,
        mid=mid,
        clip=clip_coin,
        now=now,
    )
    layers, trail_n = apply_flow_trail(
        layers, state=state, cfg=cfg, mid=mid, tick=tick, now=now
    )
    intent.bids = [ly for ly in layers if ly.side == "buy"]
    intent.asks = [ly for ly in layers if ly.side == "sell"]
    bits: list[str] = []
    if band_notes:
        bits.append(f"band_cap n={len(band_notes)}")
    if trail_n:
        bits.append(f"trail_n={trail_n}")
    if not bits:
        return intent, None
    tag = "clip_pace"
    intent.reason = f"{intent.reason}+{tag}" if intent.reason else tag
    detail = "; ".join(band_notes[:3])
    if trail_n:
        detail = (detail + "; " if detail else "") + f"trail_shifts={trail_n}"
    return intent, detail


__all__ = [
    "ClipPaceConfig",
    "ClipPaceFill",
    "ClipPaceState",
    "apply_band_cap",
    "apply_clip_pace",
    "apply_flow_trail",
    "effective_clip_coin",
    "record_clip_pace_fill",
]
