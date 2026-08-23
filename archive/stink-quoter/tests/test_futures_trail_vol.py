"""Tests for vol-scaled futures trail activate/trail bps."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params
from stink_quoter.futures.stop_loss import (
    TrailPolicy,
    parse_trail_env,
    vol_scaled_bps,
)
from stink_quoter.strategy.exit_logic import ExitBook, evaluate_exit_with_fill


def test_vol_scaled_bps_quiet_tightens_loud_widens():
    # base 20/10 with floors 12/6 caps 80/40
    quiet_act = vol_scaled_bps(20.0, 0.5, floor=12.0, cap=80.0)
    quiet_tr = vol_scaled_bps(10.0, 0.5, floor=6.0, cap=40.0)
    assert quiet_act == 12.0  # 10 floored
    assert quiet_tr == 6.0  # 5 floored

    mid_act = vol_scaled_bps(20.0, 1.0, floor=12.0, cap=80.0)
    mid_tr = vol_scaled_bps(10.0, 1.0, floor=6.0, cap=40.0)
    assert mid_act == 20.0
    assert mid_tr == 10.0

    loud_act = vol_scaled_bps(20.0, 2.0, floor=12.0, cap=80.0)
    loud_tr = vol_scaled_bps(10.0, 2.0, floor=6.0, cap=40.0)
    assert loud_act == 40.0
    assert loud_tr == 20.0

    capped = vol_scaled_bps(20.0, 10.0, floor=12.0, cap=80.0)
    assert capped == 80.0


def test_parse_trail_env_defaults_vol():
    p = futures_live_params()
    pol = parse_trail_env(p, trail_mode_raw="")
    assert pol.mode == "vol"
    act, trail = pol.resolve_at_fill(rv_ratio=2.0)
    assert act == 40.0
    assert trail == 20.0


def test_parse_trail_env_fixed():
    p = futures_live_params()
    pol = parse_trail_env(p, trail_mode_raw="fixed")
    act, trail = pol.resolve_at_fill(rv_ratio=3.0)
    assert act == float(p.exit_trail_activate_bps)
    assert trail == float(p.exit_trail_bps)


def test_engine_freezes_vol_trail_at_fill():
    p = futures_live_params()
    pol = TrailPolicy(
        mode="vol",
        base_activate_bps=20.0,
        base_trail_bps=10.0,
        activate_floor=12.0,
        activate_cap=80.0,
        trail_floor=6.0,
        trail_cap=40.0,
    )
    engine = FuturesLiveEngine(p, ["PF_HYPEUSD"], trail_policy=pol)
    pos = engine.register_fill(
        "PF_HYPEUSD",
        side="long",
        fill_px=100.0,
        size=1.0,
        depth=0.02,
        rv_ratio=2.5,
    )
    assert pos.exit_trail_activate_bps == 50.0
    assert pos.exit_trail_bps == 25.0


def test_hype_like_loud_does_not_arm_on_20bps():
    """Fixed +20 would arm; vol-scaled activate=50+ stays unarmed at +20bps peak."""
    p = futures_live_params()
    book = ExitBook(peak_px=100.0)
    # Peak +20bps — would arm under fixed 20/10, not under frozen 50/25.
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.20,
        low=100.10,
        close=100.15,
        timed_out=False,
        exit_trail_activate_bps=50.0,
        exit_trail_bps=25.0,
        trail_arm_eligible=True,
        block_trail_fire_same_eval=True,
    )
    assert not book.trail_armed
    assert slices == []

    # Same move arms under params default (+20).
    book2 = ExitBook(peak_px=100.0)
    evaluate_exit_with_fill(
        p,
        book2,
        fill_px=100.0,
        high=100.20,
        low=100.10,
        close=100.15,
        timed_out=False,
        trail_arm_eligible=True,
        block_trail_fire_same_eval=True,
    )
    assert book2.trail_armed


def test_quiet_rv_uses_floor_activate():
    pol = TrailPolicy(mode="vol", base_activate_bps=20.0, base_trail_bps=10.0)
    act, trail = pol.resolve_at_fill(rv_ratio=0.5)
    assert act == 12.0
    assert trail == 6.0
