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


def test_live_exit_ohlc_stale_last_does_not_arm_trail():
    """Regression: stale last trade must not arm trail when bid/ask already fell."""
    from stink_quoter.live.market import TickerSnap, live_exit_ohlc

    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
    )
    fill = 197.44
    tick = TickerSnap(
        pair="PF_TAOUSD",
        mid=197.515,
        bid=197.40,
        ask=197.55,
        last=198.455,
        ts=0.0,
    )
    hi, lo, cl = live_exit_ohlc(tick)
    book = init_exit_book(p, fill_px=fill, ref_high=200.0)
    slices = evaluate_exit_with_fill(
        p, book, fill_px=fill, high=hi, low=lo, close=cl, timed_out=False
    )
    assert slices == []
    assert not book.trail_armed

    book_stale = init_exit_book(p, fill_px=fill, ref_high=200.0)
    evaluate_exit_with_fill(
        p,
        book_stale,
        fill_px=fill,
        high=198.455,
        low=197.08,
        close=197.40,
        timed_out=False,
    )
    assert book_stale.trail_armed
    assert evaluate_exit_with_fill(
        p,
        book_stale,
        fill_px=fill,
        high=198.455,
        low=197.08,
        close=197.08,
        timed_out=False,
    )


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


def test_timeout_blocked_when_gross_below_min():
    """Timeout must defer when close gross is below exit_min_gross_bps."""
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=20.0,
        exit_trail_bps=10.0,
        exit_min_gross_bps=18.0,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.02,
        low=99.98,
        close=100.01,
        timed_out=True,
    )
    assert slices == []


def test_trail_cannot_arm_before_delay():
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.08,
        close=100.09,
        timed_out=False,
        trail_arm_eligible=False,
    )
    assert slices == []
    assert not book.trail_armed


def test_same_poll_arm_fire_blocked():
    """Trail must not fire on the same eval that arms it."""
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_min_gross_bps=0.0,
    )
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.05,
        close=100.06,
        timed_out=False,
        trail_arm_eligible=True,
        block_trail_fire_same_eval=True,
    )
    assert book.trail_armed
    assert slices == []
    slices2 = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.05,
        close=100.06,
        timed_out=False,
    )
    assert len(slices2) == 1 and slices2[0].reason == "trail"


def test_trail_min_armed_s_blocks_fire_until_armed_age():
    """Armed trail must not fire until trail_min_armed_s elapses."""
    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_min_gross_bps=0.0,
    )
    t0 = 1_000_000.0
    book = init_exit_book(p, fill_px=100.0, ref_high=103.0)
    arm = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.05,
        close=100.06,
        timed_out=False,
        trail_arm_eligible=True,
        block_trail_fire_same_eval=True,
        now=t0,
        trail_min_armed_s=60.0,
    )
    assert book.trail_armed and arm == []
    assert book.trail_armed_ts == t0
    early = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.05,
        close=100.06,
        timed_out=False,
        now=t0 + 30.0,
        trail_min_armed_s=60.0,
    )
    assert early == []
    late = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.10,
        low=100.05,
        close=100.06,
        timed_out=False,
        now=t0 + 60.0,
        trail_min_armed_s=60.0,
    )
    assert len(late) == 1 and late[0].reason == "trail"


def test_short_trail_min_armed_s_blocks_fire_until_armed_age():
    from stink_quoter.futures.exit_short import evaluate_short_exit, init_short_exit_book

    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_min_gross_bps=0.0,
    )
    t0 = 1_000_000.0
    fill = 100.0
    book = init_short_exit_book(p, fill_px=fill, ref_low=fill)
    arm = evaluate_short_exit(
        p,
        book,
        fill_px=fill,
        high=99.96,
        low=99.90,
        close=99.92,
        timed_out=False,
        trail_arm_eligible=True,
        block_trail_fire_same_eval=True,
        now=t0,
        trail_min_armed_s=60.0,
    )
    assert book.trail_armed and arm == []
    # Adverse bounce through trail stop, but armed age not met.
    early = evaluate_short_exit(
        p,
        book,
        fill_px=fill,
        high=99.98,
        low=99.90,
        close=99.95,
        timed_out=False,
        now=t0 + 5.0,
        trail_min_armed_s=60.0,
    )
    assert early == []
    late = evaluate_short_exit(
        p,
        book,
        fill_px=fill,
        high=99.98,
        low=99.90,
        close=99.95,
        timed_out=False,
        now=t0 + 60.0,
        trail_min_armed_s=60.0,
    )
    assert len(late) == 1 and late[0].reason == "trail"


def test_trail_min_gross_blocks_fee_eating_short_exit():
    """Regression: +8/-4 trail + mkt exit must not fire at ~4bps gross."""
    from stink_quoter.futures.exit_short import evaluate_short_exit, init_short_exit_book

    p = StinkParams(
        exit_mode="trail",
        exit_horizon_m=240,
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_min_gross_bps=8.0,
    )
    fill = 62.342
    book = init_short_exit_book(p, fill_px=fill, ref_low=fill)
    evaluate_short_exit(
        p, book, fill_px=fill, high=62.305, low=62.29, close=62.298, timed_out=False
    )
    assert book.trail_armed
    slices = evaluate_short_exit(
        p, book, fill_px=fill, high=62.36, low=62.345, close=62.352, timed_out=False
    )
    assert slices == []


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
