"""Unit tests for live flex equity → clip/net/pos sizing."""

from __future__ import annotations

from kraken_mm.live_equity import (
    EQUITY_FIELD,
    LiveEquityTracker,
    extract_portfolio_equity_usd,
    scale_knobs,
    usd_knobs,
)


def test_scale_100_reference_shape():
    s = scale_knobs(100.0)
    assert s.clip_coin == 0.0001
    assert s.max_net_delta_coin == 0.001
    assert s.max_position_coin == 0.001
    assert s.source == EQUITY_FIELD
    assert s.mode == "scale"


def test_scale_297_floors_clip_to_lot():
    s = scale_knobs(297.44)
    assert s.clip_coin == 0.0002
    assert s.max_net_delta_coin == 0.0029
    assert s.max_position_coin == 0.0029


def test_lean_clip_keeps_bootstrap_clip_scales_bands():
    """CLIP_FOLLOWS_EQUITY=0: clip stays ref; soft/hard/pos still scale."""
    s = scale_knobs(297.44, clip_follows=False)
    assert s.clip_coin == 0.0001
    assert s.max_net_delta_coin == 0.0029
    assert s.max_position_coin == 0.0029


def test_usd_knobs_btc_stays_micro_at_400e():
    """~$400 flex + BTC sleeve → clip stays 1 lot (~$8), not 0.0003."""
    s = usd_knobs(
        396.83,
        77245.5,
        util_frac=0.70,
        sleeve_frac=0.55,
        clip_usd_frac=0.05,
        max_clip_usd=12.0,
        hard_net_usd_frac=0.50,
        max_clip_coin=0.0002,
        size_decimals=4,
    )
    assert s.mode == "usd"
    assert abs(s.util_usd - 396.83 * 0.70) < 1e-6
    assert abs(s.sleeve_usd - 396.83 * 0.70 * 0.55) < 1e-6
    assert s.clip_coin == 0.0001
    assert s.clip_usd < 12.5
    assert s.clip_coin <= 0.0002
    assert s.max_net_delta_coin >= 0.0005
    assert s.max_net_delta_coin <= 0.0015


def test_usd_knobs_eth_clip_small():
    s = usd_knobs(
        396.83,
        2427.65,
        util_frac=0.70,
        sleeve_frac=0.45,
        clip_usd_frac=0.05,
        max_clip_usd=12.0,
        hard_net_usd_frac=0.75,
        max_clip_coin=0.006,
        size_decimals=3,
    )
    assert s.clip_coin <= 0.006
    assert s.clip_usd <= 12.5
    # More orders / less size: must not jump to fat research clips.
    assert s.clip_coin <= 0.005
    assert s.max_net_delta_coin >= 0.02


def test_usd_knobs_never_fat_btc_clip():
    # Even with huge equity / aggressive frac, max_clip_coin wins.
    s = usd_knobs(
        10_000.0,
        50000.0,
        util_frac=1.0,
        sleeve_frac=1.0,
        clip_usd_frac=0.50,
        max_clip_usd=12.0,
        hard_net_usd_frac=0.50,
        max_clip_coin=0.0002,
        size_decimals=4,
    )
    assert s.clip_coin <= 0.0002
    assert s.clip_usd <= 12.5


def test_lean_tracker_refresh_keeps_clip():
    t = LiveEquityTracker(
        ref_equity_usd=100.0,
        ref_clip=0.0001,
        ref_net=0.001,
        ref_pos=0.001,
        refresh_s=1.0,
        clip_follows=False,
        mode="scale",
    )
    first = t.refresh({"portfolio_value": 297.0}, now_mono=1.0, force=True)
    assert first.clip_coin == 0.0001
    assert first.max_net_delta_coin == 0.0029
    assert first.max_position_coin == 0.0029


def test_usd_tracker_refresh_from_portfolio_value():
    t = LiveEquityTracker(
        ref_equity_usd=100.0,
        ref_clip=0.0001,
        ref_net=0.001,
        ref_pos=0.001,
        refresh_s=1.0,
        mode="usd",
        util_frac=0.70,
        sleeve_frac=0.55,
        clip_usd_frac=0.05,
        max_clip_usd=12.0,
        hard_net_usd_frac=0.50,
        max_clip_coin=0.0002,
        size_decimals=4,
    )
    first = t.refresh(
        {"portfolio_value": 396.83, "available_margin": 350.0},
        now_mono=1.0,
        force=True,
        mid=77245.5,
    )
    assert first.source == EQUITY_FIELD
    assert first.mode == "usd"
    assert abs(first.equity_usd - 396.83) < 1e-9
    assert first.clip_coin == 0.0001
    assert first.sleeve_usd > 100.0


def test_extract_portfolio_value():
    assert extract_portfolio_equity_usd({"portfolio_value": 297.4}) == 297.4
    assert extract_portfolio_equity_usd({"available_margin": 280.0}) is None
    assert extract_portfolio_equity_usd({"portfolio_value": 0}) is None


def test_tracker_last_good_on_blip():
    t = LiveEquityTracker(
        ref_equity_usd=100.0,
        ref_clip=0.0001,
        ref_net=0.001,
        ref_pos=0.001,
        refresh_s=1.0,
        mode="usd",
        max_clip_coin=0.0002,
    )
    first = t.refresh(
        {"portfolio_value": 297.0}, now_mono=1.0, force=True, mid=77000.0
    )
    assert first.clip_coin == 0.0001
    kept = t.refresh({"portfolio_value": 0.0}, now_mono=10.0, force=True, mid=77000.0)
    assert kept.source == "last_good"
    assert kept.equity_usd == first.equity_usd
    assert kept.clip_coin == first.clip_coin


def test_tracker_sanity_reject_jump():
    t = LiveEquityTracker(
        ref_equity_usd=100.0,
        ref_clip=0.0001,
        ref_net=0.001,
        ref_pos=0.001,
        refresh_s=1.0,
        min_ratio=0.25,
        max_ratio=4.0,
        mode="usd",
        max_clip_coin=0.0002,
    )
    t.refresh({"portfolio_value": 300.0}, now_mono=1.0, force=True, mid=77000.0)
    kept = t.refresh({"portfolio_value": 20.0}, now_mono=20.0, force=True, mid=77000.0)
    assert kept.source == "last_good"
    assert kept.equity_usd == 300.0
