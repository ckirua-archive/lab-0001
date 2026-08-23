"""Unit tests: POC / LVN / OFIF maker entry placement helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_engine import (
    futures_live_params,
    resolve_maker_entry_limit,
)
from stink_quoter.futures.profile_short import pick_short_stink_limit_tagged
from stink_quoter.strategy.profile import build_volume_profile, pick_stink_limit_tagged


def _two_peak_profile() -> object:
    # Peaks at 101 (secondary) and 105 (POC); thin LVN around 103.
    centers_px = np.array([100.0, 101, 102, 103, 104, 105, 106], dtype=np.float64)
    prices = np.repeat(centers_px, [1, 8, 2, 1, 2, 20, 1])
    volumes = np.ones(len(prices))
    return build_volume_profile(prices, volumes, bin_size=1.0, top_hvn=2)


def test_pick_poc_below_market():
    prof = _two_peak_profile()
    px, tag = pick_stink_limit_tagged(
        prof, close=106.5, mode="poc", min_px=100.0, max_px=106.0
    )
    assert tag == "poc"
    assert abs(px - 105.5) < 1e-9


def test_poc_or_lvn_prefers_poc_then_lvn():
    prof = _two_peak_profile()
    # Band includes POC → poc.
    px, tag = pick_stink_limit_tagged(
        prof, close=106.5, mode="poc_or_lvn", min_px=100.0, max_px=106.0
    )
    assert tag == "poc" and abs(px - 105.5) < 1e-9
    # Band excludes POC (above 104) → lvn in thin region.
    px2, tag2 = pick_stink_limit_tagged(
        prof, close=104.5, mode="poc_or_lvn", min_px=100.0, max_px=103.5
    )
    assert tag2 == "lvn"
    assert np.isfinite(px2) and px2 < 104.5


def test_short_poc_or_lvn_above_market():
    prof = _two_peak_profile()
    px, tag = pick_short_stink_limit_tagged(
        prof, close=100.5, mode="poc_or_lvn", min_px=101.0, max_px=106.0
    )
    assert tag == "poc"
    assert abs(px - 105.5) < 1e-9


def test_resolve_maker_prefers_poc_then_ofif_then_lvn():
    px, tag = resolve_maker_entry_limit(
        profile_px=100.0, profile_tag="poc", ofif_px=99.5, mode="poc_or_lvn"
    )
    assert tag == "poc" and abs(px - 100.0) < 1e-12
    px, tag = resolve_maker_entry_limit(
        profile_px=99.0, profile_tag="lvn", ofif_px=99.5, mode="poc_or_lvn"
    )
    assert tag == "ofif_gap" and abs(px - 99.5) < 1e-12
    px, tag = resolve_maker_entry_limit(
        profile_px=99.0, profile_tag="lvn", ofif_px=float("nan"), mode="poc_or_lvn"
    )
    assert tag == "lvn" and abs(px - 99.0) < 1e-12


def test_futures_live_exit_and_placement_defaults():
    p = futures_live_params(equity_usd=100.0)
    assert p.exit_min_gross_bps == 18.0
    assert p.exit_trail_activate_bps == 20.0
    assert p.exit_trail_bps == 10.0
    assert p.placement_mode == "poc_or_lvn"
    p.validate()
