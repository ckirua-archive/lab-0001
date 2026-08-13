"""Unit tests for structured exit modes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.strategy.exit_logic import (
    ExitBook,
    evaluate_exit_with_fill,
    init_exit_book,
)
from stink_quoter.strategy.profile import pick_hvn_above, tp_from_hvn_levels, build_volume_profile
from stink_quoter.strategy.stink import StinkParams


def test_hvn_tp_hits_target():
    p = StinkParams(exit_mode="hvn_tp", exit_horizon_m=15, exit_hvn_min_bps=5, exit_hvn_max_bps=80)
    book = init_exit_book(
        p, fill_px=100.0, ref_high=103.0, hvn_levels_row=np.array([99.0, 100.8, 102.0])
    )
    assert abs(book.tp_px - 100.8) < 1e-9
    slices = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.9, low=100.1, close=100.5, timed_out=False
    )
    assert len(slices) == 1 and slices[0].reason == "tp_hvn"


def test_trail_activates_and_stops():
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=12.0,
        exit_trail_bps=6.0,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    # Peak to +20 bps → armed; then pullback through trail.
    s1 = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.20, low=100.15, close=100.18, timed_out=False
    )
    assert s1 == []
    assert book.trail_armed
    s2 = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.20, low=100.10, close=100.12, timed_out=False
    )
    assert len(s2) == 1 and s2[0].reason == "trail"


def test_scale_hvn_then_timeout():
    p = StinkParams(
        exit_mode="scale_hvn",
        exit_horizon_m=15,
        exit_scale_frac=0.5,
        exit_hvn_min_bps=5,
        exit_hvn_max_bps=80,
    )
    book = init_exit_book(
        p, fill_px=100.0, ref_high=103.0, hvn_levels_row=np.array([100.6])
    )
    slices = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.7, low=100.0, close=100.2, timed_out=True
    )
    assert len(slices) == 2
    assert slices[0].reason == "scale_hvn" and abs(slices[0].size_frac - 0.5) < 1e-12
    assert slices[1].reason == "timeout" and slices[1].size_frac == 1.0


def test_trail_scale_on_activate():
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=30,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_scale_on_activate=True,
        exit_scale_frac=0.5,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    # Peak to activate (+8bps=100.08); keep low above trail stop (~peak*0.9996).
    slices = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.10, low=100.09, close=100.095, timed_out=False
    )
    assert book.trail_armed and book.scaled_out
    assert len(slices) == 1
    assert slices[0].reason == "scale_activate"
    assert abs(slices[0].size_frac - 0.5) < 1e-12


def test_trail_early_flatten_unarmed():
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=30,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.02,
        low=99.98,
        close=100.0,
        timed_out=False,
        early_flatten=True,
    )
    assert len(slices) == 1 and slices[0].reason == "early_flatten"


def test_trail_partial_tp_bps():
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=30,
        exit_trail_activate_bps=20.0,
        exit_trail_bps=4.0,
        exit_partial_tp_bps=6.0,
        exit_scale_frac=0.4,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    slices = evaluate_exit_with_fill(
        p, book, fill_px=100.0, high=100.07, low=100.01, close=100.05, timed_out=False
    )
    assert book.scaled_out and not book.trail_armed
    assert len(slices) == 1
    assert slices[0].reason == "tp_partial"
    assert abs(slices[0].size_frac - 0.4) < 1e-12


def test_pick_hvn_above_band():
    prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0], dtype=np.float64)
    volumes = np.array([1.0, 10.0, 2.0, 10.0, 1.0], dtype=np.float64)
    # Repeat to form peaks
    px = np.repeat(prices, [1, 20, 2, 20, 1])
    vol = np.ones(len(px))
    prof = build_volume_profile(px, vol, bin_size=1.0, top_hvn=2)
    tp = pick_hvn_above(prof, fill_px=100.5, min_bps=5, max_bps=500)
    assert np.isfinite(tp) and tp > 100.5
    assert np.isfinite(
        tp_from_hvn_levels(np.array([100.6, 103.0]), 100.0, min_bps=5, max_bps=80)
    )
