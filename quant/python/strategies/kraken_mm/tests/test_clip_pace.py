"""Clip pace / B_clip_schedule anti-stack (pure, no I/O)."""

from __future__ import annotations

from kraken_mm.strategy.clip_pace import (
    ClipPaceConfig,
    ClipPaceState,
    apply_band_cap,
    apply_clip_pace,
    apply_flow_trail,
    effective_clip_coin,
    record_clip_pace_fill,
)
from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer


def _cfg(**kwargs) -> ClipPaceConfig:
    base = dict(
        enabled=True,
        clip_mult=0.5,
        band_cap=True,
        band_bps=5.0,
        band_window_s=15.0,
        band_max_mult=1.5,
        flow_trail=False,
        trail_bps=4.0,
        trail_ttl_s=8.0,
    )
    base.update(kwargs)
    return ClipPaceConfig(**base)


def test_effective_clip_halves_when_enabled():
    assert abs(effective_clip_coin(0.004, _cfg()) - 0.002) < 1e-12
    assert abs(effective_clip_coin(0.004, _cfg(enabled=False)) - 0.004) < 1e-12


def test_band_cap_blocks_reload_same_level():
    """Do not push the same price level until max size — second full clip drops."""
    cfg = _cfg()
    st = ClipPaceState()
    mid = 2500.0
    clip = 0.002
    # First fill at L0 burn almost the whole 1.5x cap.
    record_clip_pace_fill(st, side="buy", price=2499.0, size=0.003, ts=10.0)
    layers = [QuoteLayer("buy", 2499.0, 0.002, 0)]
    out, notes = apply_band_cap(
        layers, state=st, cfg=cfg, mid=mid, clip=clip, now=12.0
    )
    assert notes, "expected shrink/drop note"
    # Cap = 0.002 * 2500 * 1.5 = 7.5; used = 2499*0.003 approx 7.497 → room tiny
    assert not out or out[0].size < 0.002 - 1e-6


def test_band_cap_allows_far_price():
    cfg = _cfg()
    st = ClipPaceState()
    mid = 2500.0
    clip = 0.002
    record_clip_pace_fill(st, side="buy", price=2499.0, size=0.003, ts=10.0)
    # 20 bps away (> 5 bps band) → full size kept
    far = mid * (1.0 - 20e-4)
    layers = [QuoteLayer("buy", far, 0.002, 0)]
    out, notes = apply_band_cap(
        layers, state=st, cfg=cfg, mid=mid, clip=clip, now=12.0
    )
    assert len(out) == 1
    assert abs(out[0].size - 0.002) < 1e-12
    assert not notes


def test_flow_trail_shifts_same_side_away():
    cfg = _cfg(flow_trail=True, trail_bps=4.0)
    st = ClipPaceState()
    record_clip_pace_fill(st, side="buy", price=2500.0, size=0.002, ts=10.0)
    layers = [QuoteLayer("buy", 2500.0, 0.002, 0)]
    out, n = apply_flow_trail(
        layers, state=st, cfg=cfg, mid=2500.0, tick=0.1, now=11.0
    )
    assert n == 1
    assert out[0].price < 2500.0


def test_apply_clip_pace_tags_reason():
    cfg = _cfg()
    st = ClipPaceState()
    record_clip_pace_fill(st, side="sell", price=2501.0, size=0.004, ts=1.0)
    intent = QuoteIntent(
        symbol="PF_ETHUSD",
        bids=[],
        asks=[QuoteLayer("sell", 2501.0, 0.002, 0)],
        reason="join_as",
    )
    out, note = apply_clip_pace(
        intent, st, cfg=cfg, mid=2500.0, tick=0.1, clip_coin=0.002, now=2.0
    )
    assert note
    assert "clip_pace" in (out.reason or "")
